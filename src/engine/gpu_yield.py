"""Inter-frame GPU yield monitor & two-tier VRAM offload controller.

Detects other high-load GPU processes via NVML between completed frames:
- Fast path (< 1 ms) when no other GPU workload is competing.
- Tier 1 (Pause): pauses between frames when another process uses high GPU compute/graphics.
- Tier 2 (Offload): only moves our GPU tensors/models to CPU RAM if other processes' VRAM
  usage exceeds the configured VRAM threshold, then restores automatically on resume.
"""

from __future__ import annotations

import ctypes
import gc
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable

import torch

_NVML_SUCCESS = 0
_NVML_ERROR_NOT_FOUND = 6
_NVML_ERROR_INSUFFICIENT_SIZE = 7
_NVML_VALUE_NOT_AVAILABLE = 0xFFFFFFFFFFFFFFFF


class _c_nvmlMemory_t(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _c_nvmlUtilization_t(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class _c_nvmlProcessInfo_v1_t(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
    ]


class _c_nvmlProcessInfo_v2_t(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class _c_nvmlProcessUtilizationSample_t(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("timeStamp", ctypes.c_ulonglong),
        ("smUtil", ctypes.c_uint),
        ("memUtil", ctypes.c_uint),
        ("encUtil", ctypes.c_uint),
        ("decUtil", ctypes.c_uint),
    ]


def release_gpu_memory_pools() -> None:
    """Force garbage collection and return unused PyTorch/CuPy VRAM pools to the CUDA driver."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    cp = sys.modules.get("cupy")
    if cp is not None:
        try:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _proc_name(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/comm", "r", encoding="utf-8", errors="replace") as f:
            name = f.read().strip()
        if name:
            return name
    except OSError:
        pass
    return str(pid)


@dataclass
class GpuYieldConfig:
    """Thresholds and timing parameters for inter-frame GPU yielding."""

    enabled: bool = False
    util_threshold: float = 35.0
    vram_threshold: float = 0.45
    poll_interval: float = 2.0
    resume_cooldown: float = 4.0
    device_index: int = 0

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.util_threshold) <= 100.0):
            raise ValueError(f"util_threshold must be in [0, 100], got {self.util_threshold}")
        if float(self.vram_threshold) <= 0.0:
            raise ValueError(f"vram_threshold must be > 0, got {self.vram_threshold}")
        if float(self.poll_interval) <= 0.0:
            raise ValueError(f"poll_interval must be > 0, got {self.poll_interval}")
        if float(self.resume_cooldown) < 0.0:
            raise ValueError(f"resume_cooldown must be >= 0, got {self.resume_cooldown}")
        if int(self.device_index) < 0:
            raise ValueError(f"device_index must be >= 0, got {self.device_index}")
        self.util_threshold = float(self.util_threshold)
        self.vram_threshold = float(self.vram_threshold)
        self.poll_interval = float(self.poll_interval)
        self.resume_cooldown = float(self.resume_cooldown)
        self.device_index = int(self.device_index)

    def vram_limit_mib(self, total_vram_mib: float) -> float:
        if self.vram_threshold <= 1.0:
            return float(self.vram_threshold) * float(total_vram_mib)
        return float(self.vram_threshold)

    def resume_util_threshold(self) -> float:
        return min(self.util_threshold, max(5.0, self.util_threshold * 0.6))

    def resume_vram_mib(self, total_vram_mib: float) -> float:
        if self.vram_threshold <= 1.0:
            return max(0.0, (self.vram_threshold - 0.08) * float(total_vram_mib))
        margin = min(512.0, self.vram_threshold * 0.15)
        return max(0.0, self.vram_threshold - margin)


@dataclass
class GpuSnapshot:
    total_vram_mib: float
    used_vram_mib: float
    free_vram_mib: float
    my_vram_mib: float
    other_vram_mib: float
    global_gpu_util: float
    other_proc_util: float | None
    other_procs: list[tuple[int, str, float, float]] = field(default_factory=list)


class NvmlGpuProbe:
    """Lightweight NVML GPU probe via ctypes (no extra Python package dependency)."""

    def __init__(self, device_index: int = 0) -> None:
        self._lib = None
        self._initialized = False
        self._handle = ctypes.c_void_p()
        self._device_index = int(device_index)
        self._my_pid = os.getpid()

        lib = None
        for name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("Could not load libnvidia-ml.so.1 or libnvidia-ml.so")

        rc = lib.nvmlInit_v2()
        if rc != _NVML_SUCCESS:
            raise RuntimeError(f"nvmlInit_v2 failed with code {rc}")
        self._lib = lib
        self._initialized = True

        try:
            self._handle = self._resolve_handle(self._device_index)
        except Exception:
            self.close()
            raise

    def _resolve_handle(self, logical_idx: int) -> ctypes.c_void_p:
        handle = ctypes.c_void_p()
        cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if cuda_vis and cuda_vis.lower() not in ("all", "void"):
            tokens = [t.strip() for t in cuda_vis.split(",") if t.strip()]
            if logical_idx < len(tokens):
                tok = tokens[logical_idx]
                if tok.startswith(("GPU-", "MIG-")):
                    fn_uuid = getattr(self._lib, "nvmlDeviceGetHandleByUUID", None)
                    if fn_uuid is not None:
                        rc = fn_uuid(tok.encode("utf-8"), ctypes.byref(handle))
                        if rc == _NVML_SUCCESS:
                            return handle
                else:
                    try:
                        phys_idx = int(tok)
                        rc = self._lib.nvmlDeviceGetHandleByIndex_v2(phys_idx, ctypes.byref(handle))
                        if rc == _NVML_SUCCESS:
                            return handle
                    except ValueError:
                        pass

        rc = self._lib.nvmlDeviceGetHandleByIndex_v2(logical_idx, ctypes.byref(handle))
        if rc != _NVML_SUCCESS:
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({logical_idx}) failed with code {rc}")
        return handle

    def _query_running_procs(self, total_bytes: int) -> dict[int, float]:
        """Return {pid: vram_mib} across compute & graphics NVML process lists."""
        proc_vram: dict[int, float] = {}
        fn_groups = [
            ("nvmlDeviceGetComputeRunningProcesses_v3", _c_nvmlProcessInfo_v2_t),
            ("nvmlDeviceGetComputeRunningProcesses_v2", _c_nvmlProcessInfo_v2_t),
            ("nvmlDeviceGetComputeRunningProcesses", _c_nvmlProcessInfo_v1_t),
        ]
        gfx_groups = [
            ("nvmlDeviceGetGraphicsRunningProcesses_v3", _c_nvmlProcessInfo_v2_t),
            ("nvmlDeviceGetGraphicsRunningProcesses_v2", _c_nvmlProcessInfo_v2_t),
            ("nvmlDeviceGetGraphicsRunningProcesses", _c_nvmlProcessInfo_v1_t),
        ]

        for candidates in (fn_groups, gfx_groups):
            fn = None
            struct_cls = None
            for fn_name, cls in candidates:
                fn = getattr(self._lib, fn_name, None)
                if fn is not None:
                    struct_cls = cls
                    break
            if fn is None or struct_cls is None:
                continue

            cap = 64
            for _ in range(4):
                cnt = ctypes.c_uint(cap)
                arr = (struct_cls * cap)()
                rc = fn(self._handle, ctypes.byref(cnt), arr)
                if rc == _NVML_ERROR_INSUFFICIENT_SIZE:
                    cap = max(cap * 2, int(cnt.value) + 8)
                    continue
                if rc == _NVML_SUCCESS:
                    for i in range(min(int(cnt.value), cap)):
                        pid = int(arr[i].pid)
                        if pid <= 0:
                            continue
                        raw_mem = int(arr[i].usedGpuMemory)
                        if raw_mem >= (1 << 63) or raw_mem == _NVML_VALUE_NOT_AVAILABLE or raw_mem > total_bytes * 2:
                            mem_mib = 0.0
                        else:
                            mem_mib = raw_mem / 1048576.0
                        if pid not in proc_vram or mem_mib > proc_vram[pid]:
                            proc_vram[pid] = mem_mib
                break

        return proc_vram

    def _query_other_proc_util(self) -> tuple[float | None, dict[int, float]]:
        """Query most recent SM utilization sample per non-self PID over the last 2s."""
        fn = getattr(self._lib, "nvmlDeviceGetProcessUtilization", None)
        if fn is None:
            return None, {}

        since_us = max(0, int(time.time() * 1_000_000) - 2_000_000)
        cap = 128
        for _ in range(4):
            cnt = ctypes.c_uint(cap)
            samples = (_c_nvmlProcessUtilizationSample_t * cap)()
            rc = fn(self._handle, samples, ctypes.byref(cnt), ctypes.c_ulonglong(since_us))
            if rc == _NVML_ERROR_INSUFFICIENT_SIZE:
                cap = max(cap * 2, int(cnt.value) + 16)
                continue
            if rc == _NVML_ERROR_NOT_FOUND:
                return 0.0, {}
            if rc != _NVML_SUCCESS:
                return None, {}

            latest_by_pid: dict[int, tuple[int, float]] = {}
            n = min(int(cnt.value), cap)
            for i in range(n):
                s = samples[i]
                pid = int(s.pid)
                if pid <= 0 or pid == self._my_pid:
                    continue
                ts = int(s.timeStamp)
                sm = float(s.smUtil)
                prev = latest_by_pid.get(pid)
                if prev is None or ts >= prev[0]:
                    latest_by_pid[pid] = (ts, sm)

            per_pid_sm = {pid: sm for pid, (_, sm) in latest_by_pid.items()}
            total_other_sm = min(100.0, sum(per_pid_sm.values()))
            return total_other_sm, per_pid_sm

        return None, {}

    def snapshot(self) -> GpuSnapshot:
        if not self._initialized or self._lib is None:
            raise RuntimeError("NvmlGpuProbe has been closed")

        mem = _c_nvmlMemory_t()
        rc_mem = self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem))
        if rc_mem != _NVML_SUCCESS:
            raise RuntimeError(f"nvmlDeviceGetMemoryInfo failed with code {rc_mem}")

        util = _c_nvmlUtilization_t()
        rc_util = self._lib.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(util))
        global_util = float(util.gpu) if rc_util == _NVML_SUCCESS else 0.0

        total_mib = mem.total / 1048576.0
        used_mib = mem.used / 1048576.0
        free_mib = mem.free / 1048576.0

        proc_vram = self._query_running_procs(total_bytes=int(mem.total))
        if self._my_pid in proc_vram:
            my_vram_mib = proc_vram[self._my_pid]
        elif torch.cuda.is_available():
            try:
                my_vram_mib = torch.cuda.memory_reserved(self._device_index) / 1048576.0
            except Exception:
                my_vram_mib = 0.0
        else:
            my_vram_mib = 0.0
        my_vram_mib = min(used_mib, max(0.0, my_vram_mib))
        other_vram_mib = max(0.0, used_mib - my_vram_mib)

        other_proc_util, per_pid_sm = self._query_other_proc_util()

        other_pids = (set(proc_vram.keys()) | set(per_pid_sm.keys())) - {self._my_pid}
        other_procs: list[tuple[int, str, float, float]] = []
        for pid in other_pids:
            sm = float(per_pid_sm.get(pid, 0.0))
            vram = float(proc_vram.get(pid, 0.0))
            if sm > 0.0 or vram > 0.0:
                other_procs.append((pid, _proc_name(pid), sm, vram))
        other_procs.sort(key=lambda item: (item[2], item[3]), reverse=True)

        return GpuSnapshot(
            total_vram_mib=total_mib,
            used_vram_mib=used_mib,
            free_vram_mib=free_mib,
            my_vram_mib=my_vram_mib,
            other_vram_mib=other_vram_mib,
            global_gpu_util=global_util,
            other_proc_util=other_proc_util,
            other_procs=other_procs,
        )

    def my_vram_mib(self) -> float:
        return self.snapshot().my_vram_mib

    def close(self) -> None:
        if self._initialized and self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
            self._initialized = False
            self._lib = None


class _SmiGpuProbe:
    """Fallback GPU probe using nvidia-smi CLI if libnvidia-ml cannot be loaded."""

    def __init__(self, device_index: int = 0) -> None:
        self._device_index = int(device_index)
        self._my_pid = os.getpid()

    def snapshot(self) -> GpuSnapshot:
        gpu_out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={self._device_index}",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3.0,
        ).strip()
        parts = [float(x.strip()) for x in gpu_out.splitlines()[0].split(",")]
        total_mib, used_mib, free_mib, global_util = parts[:4]

        my_vram_mib = 0.0
        other_procs: list[tuple[int, str, float, float]] = []
        apps_out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={self._device_index}",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3.0,
        ).strip()
        for line in apps_out.splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) < 2:
                continue
            try:
                pid = int(cols[0])
                mem = float(cols[1]) if cols[1].replace(".", "", 1).isdigit() else 0.0
            except ValueError:
                continue
            if pid == self._my_pid:
                my_vram_mib = max(my_vram_mib, mem)
            elif mem > 0.0:
                other_procs.append((pid, _proc_name(pid), 0.0, mem))

        if my_vram_mib == 0.0 and torch.cuda.is_available():
            try:
                my_vram_mib = torch.cuda.memory_reserved(self._device_index) / 1048576.0
            except Exception:
                my_vram_mib = 0.0
        my_vram_mib = min(used_mib, max(0.0, my_vram_mib))
        other_vram_mib = max(0.0, used_mib - my_vram_mib)
        other_procs.sort(key=lambda item: item[3], reverse=True)

        return GpuSnapshot(
            total_vram_mib=total_mib,
            used_vram_mib=used_mib,
            free_vram_mib=free_mib,
            my_vram_mib=my_vram_mib,
            other_vram_mib=other_vram_mib,
            global_gpu_util=global_util,
            other_proc_util=None,
            other_procs=other_procs,
        )

    def my_vram_mib(self) -> float:
        return self.snapshot().my_vram_mib

    def close(self) -> None:
        return


def create_gpu_probe(device_index: int = 0, log_fn: Callable[[str], None] = print):
    """Create the fastest available GPU probe (NVML first, nvidia-smi fallback)."""
    try:
        return NvmlGpuProbe(device_index=device_index)
    except Exception as exc_nvml:
        try:
            probe = _SmiGpuProbe(device_index=device_index)
            probe.snapshot()
            log_fn(f"[GpuYield] NVML unavailable ({exc_nvml}); using nvidia-smi fallback.")
            return probe
        except Exception as exc_smi:
            log_fn(
                f"[GpuYield] Warning: neither NVML ({exc_nvml}) nor nvidia-smi ({exc_smi}) "
                f"is available; running without GPU yield."
            )
            return None


def _format_top_procs(procs: list[tuple[int, str, float, float]], limit: int = 3) -> str:
    if not procs:
        return "none"
    items = []
    for pid, name, sm, vram in procs[:limit]:
        items.append(f"{name}#{pid}(sm={sm:.0f}%,vram={vram:.0f}MiB)")
    return ", ".join(items)


class GpuYieldController:
    """Between-frame GPU monitor implementing pause + hysteresis + two-tier VRAM offload."""

    def __init__(
        self,
        config: GpuYieldConfig,
        probe=None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.perf_counter,
        log_fn: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._log = log_fn
        self._owns_probe = probe is None and bool(config.enabled)
        if probe is not None:
            self._probe = probe
        elif config.enabled:
            self._probe = create_gpu_probe(device_index=config.device_index, log_fn=log_fn)
        else:
            self._probe = None

    def close(self) -> None:
        if self._owns_probe and self._probe is not None and hasattr(self._probe, "close"):
            self._probe.close()
        self._probe = None

    def _maybe_sync_cuda(self, has_cuda_activity: bool) -> None:
        if has_cuda_activity and torch.cuda.is_available():
            torch.cuda.synchronize()

    def wait_if_busy(
        self,
        frame_idx: int,
        offload_cb: Callable[[], None],
        restore_cb: Callable[[], None],
        has_cuda_activity: bool = True,
    ) -> dict:
        """Check GPU load before starting frame_idx; pause and/or offload if another task competes."""
        if not self.config.enabled or self._probe is None:
            return {"paused": False, "offloaded": False, "paused_s": 0.0}

        self._maybe_sync_cuda(has_cuda_activity)
        snap = self._probe.snapshot()
        vram_limit = self.config.vram_limit_mib(snap.total_vram_mib)
        vram_high = snap.other_vram_mib >= vram_limit

        if not has_cuda_activity:
            other_util = max(snap.global_gpu_util, snap.other_proc_util or 0.0)
        else:
            # Running right after our own frame: ignore global trailing util, rely on per-PID other util
            other_util = snap.other_proc_util if snap.other_proc_util is not None else 0.0

        util_high = other_util >= self.config.util_threshold
        if not (util_high or vram_high):
            return {"paused": False, "offloaded": False, "paused_s": 0.0}

        t_pause0 = self._clock()
        reasons = []
        if util_high:
            reasons.append(f"other_util={other_util:.0f}%>={self.config.util_threshold:.0f}%")
        if vram_high:
            reasons.append(
                f"other_vram={snap.other_vram_mib:.0f}/{snap.total_vram_mib:.0f}MiB>={vram_limit:.0f}MiB"
            )
        self._log(
            f"[GpuYield] Frame {frame_idx:04d} pausing ({', '.join(reasons)}; "
            f"procs=[{_format_top_procs(snap.other_procs)}])"
        )

        offloaded = False
        if vram_high:
            before_mib = snap.my_vram_mib
            offload_cb()
            offloaded = True
            after_mib = self._probe.my_vram_mib()
            self._log(
                f"[GpuYield] Offloaded GPU cache/state to CPU RAM "
                f"(my_vram {before_mib:.0f} -> {after_mib:.0f} MiB)"
            )
        else:
            self._log(
                f"[GpuYield] Keeping model/state resident on GPU for fast resume "
                f"(other_vram={snap.other_vram_mib:.0f}/{vram_limit:.0f} MiB limit)"
            )

        resume_util = self.config.resume_util_threshold()
        resume_vram = self.config.resume_vram_mib(snap.total_vram_mib)
        clear_since: float | None = None
        last_heartbeat = t_pause0

        while True:
            self._sleep(self.config.poll_interval)
            now = self._clock()
            snap = self._probe.snapshot()

            # While sleeping we submit zero GPU kernels, so global util reflects external tasks too.
            eff_util = max(snap.global_gpu_util, snap.other_proc_util or 0.0)

            if not offloaded and snap.other_vram_mib >= vram_limit:
                before_mib = snap.my_vram_mib
                offload_cb()
                offloaded = True
                after_mib = self._probe.my_vram_mib()
                self._log(
                    f"[GpuYield] Other VRAM rose to {snap.other_vram_mib:.0f} MiB >= {vram_limit:.0f} MiB; "
                    f"offloaded to CPU RAM (my_vram {before_mib:.0f} -> {after_mib:.0f} MiB)"
                )

            if eff_util <= resume_util and snap.other_vram_mib <= resume_vram:
                if clear_since is None:
                    clear_since = now
                if (now - clear_since) >= self.config.resume_cooldown:
                    break
            else:
                clear_since = None

            if (now - last_heartbeat) >= 30.0:
                last_heartbeat = now
                self._log(
                    f"[GpuYield] Waiting ({now - t_pause0:.0f}s elapsed) | "
                    f"util={eff_util:.0f}% (resume<={resume_util:.0f}%) | "
                    f"other_vram={snap.other_vram_mib:.0f}MiB (resume<={resume_vram:.0f}MiB) | "
                    f"offloaded={offloaded}"
                )

        if offloaded:
            restore_cb()
            self._log("[GpuYield] Restored CPU-offloaded state/cache back to CUDA.")

        paused_s = self._clock() - t_pause0
        self._log(
            f"[GpuYield] Resuming at frame {frame_idx:04d} after {paused_s:.1f}s pause "
            f"(util={eff_util:.0f}%, other_vram={snap.other_vram_mib:.0f} MiB, offloaded={offloaded})"
        )
        return {"paused": True, "offloaded": offloaded, "paused_s": paused_s}
