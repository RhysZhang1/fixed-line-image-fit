import os
import sys

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
_CUR_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.abspath(os.path.join(_CUR_DIR, "..", "..", "src"))
for _p in (_CUR_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import math
import time
import cupy as cp
import numpy as np
import torch

from renderer import hard_render_lines

_RADON_CUDA_SRC = r"""
extern "C" __global__ void eval_radon_candidates_kernel(
    const float4* __restrict__ target4, // (H, W) float4
    const float4* __restrict__ canvas4, // (H, W) float4
    float* __restrict__ out_gains,      // (K,)
    float* __restrict__ out_lines,      // (K, 5)
    int H,
    int W,
    int n_theta,
    int n_rho,
    float width,
    float alpha,
    float theta_off,
    float u_off,
    int min_pixels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int K = n_theta * n_rho;
    if (idx >= K) return;

    int i_th = idx / n_rho;
    int i_r  = idx % n_rho;

    float th = ((float)i_th + theta_off) * (3.14159265358979323846f / (float)n_theta);
    float cos_t = cosf(th);
    float sin_t = sinf(th);

    float hw = 0.5f * width;
    float half_w = 0.5f * (float)W;
    float half_h = 0.5f * (float)H;
    float rho_bound = half_w * fabsf(cos_t) + half_h * fabsf(sin_t) + hw;

    // u in (-1, 1)
    float u = (((float)i_r + u_off) / (float)n_rho) * 2.0f - 1.0f;
    float rho = u * rho_bound;

    int m_l = 0;
    float s_tr = 0.0f, s_tg = 0.0f, s_tb = 0.0f;
    float s_cr = 0.0f, s_cg = 0.0f, s_cb = 0.0f;
    float s_tc = 0.0f, s_cc = 0.0f;

    if (fabsf(cos_t) >= fabsf(sin_t)) {
        float inv_cos = 1.0f / cos_t;
        float dx = hw * fabsf(inv_cos);
        for (int iy = 0; iy < H; ++iy) {
            float y = ((float)iy + 0.5f) - half_h;
            float xc = (rho - y * sin_t) * inv_cos;
            int ix_min = (int)ceilf(xc - dx + half_w - 0.5f);
            int ix_max = (int)floorf(xc + dx + half_w - 0.5f);
            if (ix_min < 0) ix_min = 0;
            if (ix_max >= W) ix_max = W - 1;
            int row_off = iy * W;
            for (int ix = ix_min; ix <= ix_max; ++ix) {
                float x = ((float)ix + 0.5f) - half_w;
                float s = x * cos_t + y * sin_t - rho;
                if (fabsf(s) <= hw) {
                    int p = row_off + ix;
                    float4 tv = __ldg(&target4[p]);
                    float4 cv = __ldg(&canvas4[p]);
                    m_l += 1;
                    s_tr += tv.x; s_tg += tv.y; s_tb += tv.z;
                    s_cr += cv.x; s_cg += cv.y; s_cb += cv.z;
                    s_tc += tv.x * cv.x + tv.y * cv.y + tv.z * cv.z;
                    s_cc += cv.x * cv.x + cv.y * cv.y + cv.z * cv.z;
                }
            }
        }
    } else {
        float inv_sin = 1.0f / sin_t;
        float dy = hw * fabsf(inv_sin);
        for (int ix = 0; ix < W; ++ix) {
            float x = ((float)ix + 0.5f) - half_w;
            float yc = (rho - x * cos_t) * inv_sin;
            int iy_min = (int)ceilf(yc - dy + half_h - 0.5f);
            int iy_max = (int)floorf(yc + dy + half_h - 0.5f);
            if (iy_min < 0) iy_min = 0;
            if (iy_max >= H) iy_max = H - 1;
            for (int iy = iy_min; iy <= iy_max; ++iy) {
                float y = ((float)iy + 0.5f) - half_h;
                float s = x * cos_t + y * sin_t - rho;
                if (fabsf(s) <= hw) {
                    int p = iy * W + ix;
                    float4 tv = __ldg(&target4[p]);
                    float4 cv = __ldg(&canvas4[p]);
                    m_l += 1;
                    s_tr += tv.x; s_tg += tv.y; s_tb += tv.z;
                    s_cr += cv.x; s_cg += cv.y; s_cb += cv.z;
                    s_tc += tv.x * cv.x + tv.y * cv.y + tv.z * cv.z;
                    s_cc += cv.x * cv.x + cv.y * cv.y + cv.z * cv.z;
                }
            }
        }
    }

    if (m_l < min_pixels) {
        out_gains[idx] = -1e30f;
        int lo = idx * 5;
        out_lines[lo + 0] = rho;
        out_lines[lo + 1] = th;
        out_lines[lo + 2] = 0.0f;
        out_lines[lo + 3] = 0.0f;
        out_lines[lo + 4] = 0.0f;
        return;
    }

    float mf = (float)m_l;
    float oma = 1.0f - alpha;
    float inv_am = 1.0f / (alpha * mf);

    float dr = s_tr - oma * s_cr;
    float dg = s_tg - oma * s_cg;
    float db = s_tb - oma * s_cb;

    float cr_opt = fminf(1.0f, fmaxf(0.0f, dr * inv_am));
    float cg_opt = fminf(1.0f, fmaxf(0.0f, dg * inv_am));
    float cb_opt = fminf(1.0f, fmaxf(0.0f, db * inv_am));

    float a2m = alpha * alpha * mf;
    float gain = 2.0f * alpha * (cr_opt * dr + cg_opt * dg + cb_opt * db)
               - a2m * (cr_opt * cr_opt + cg_opt * cg_opt + cb_opt * cb_opt)
               - 2.0f * alpha * s_tc
               + alpha * (2.0f - alpha) * s_cc;

    out_gains[idx] = gain;
    int lo = idx * 5;
    out_lines[lo + 0] = rho;
    out_lines[lo + 1] = th;
    out_lines[lo + 2] = cr_opt;
    out_lines[lo + 3] = cg_opt;
    out_lines[lo + 4] = cb_opt;
}

extern "C" __global__ void apply_single_line_kernel(
    float4* __restrict__ canvas4, // (H, W) float4 in-place
    const float* __restrict__ line_ptr, // (5,)
    int H,
    int W,
    float width,
    float alpha
) {
    int ix = blockIdx.x * 16 + threadIdx.x;
    int iy = blockIdx.y * 16 + threadIdx.y;
    if (ix >= W || iy >= H) return;

    float rho = line_ptr[0];
    float th  = line_ptr[1];
    float lr  = line_ptr[2];
    float lg  = line_ptr[3];
    float lb  = line_ptr[4];

    float x = ((float)ix + 0.5f) - 0.5f * (float)W;
    float y = ((float)iy + 0.5f) - 0.5f * (float)H;
    float s = x * cosf(th) + y * sinf(th) - rho;
    if (fabsf(s) <= 0.5f * width) {
        int p = iy * W + ix;
        float4 cv = canvas4[p];
        float oma = 1.0f - alpha;
        cv.x = oma * cv.x + alpha * lr;
        cv.y = oma * cv.y + alpha * lg;
        cv.z = oma * cv.z + alpha * lb;
        canvas4[p] = cv;
    }
}
"""

_RADON_MOD = None


def _get_radon_kernels():
    global _RADON_MOD
    if _RADON_MOD is None:
        _RADON_MOD = cp.RawModule(code=_RADON_CUDA_SRC, options=("--use_fast_math",))
        _RADON_MOD.get_function("eval_radon_candidates_kernel")
        _RADON_MOD.get_function("apply_single_line_kernel")
    return (
        _RADON_MOD.get_function("eval_radon_candidates_kernel"),
        _RADON_MOD.get_function("apply_single_line_kernel"),
    )


def _ext_stream():
    return cp.cuda.Stream.from_external(torch.cuda.current_stream())


def _to_float4(hw3: torch.Tensor) -> torch.Tensor:
    H, W, _ = hw3.shape
    out = torch.zeros((H, W, 4), device=hw3.device, dtype=torch.float32)
    out[..., :3] = hw3
    return out


@torch.no_grad()
def eval_radon_candidates(
    target: torch.Tensor,
    canvas: torch.Tensor,
    width: float,
    alpha: float,
    n_theta: int = 128,
    n_rho: int = 256,
    theta_off: float = 0.5,
    u_off: float = 0.5,
    min_pixels: int = 16,
    _target4: torch.Tensor | None = None,
    _canvas4: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate all n_theta * n_rho candidate lines and return (gains, lines)."""
    H, W, _ = target.shape
    t4 = _target4 if _target4 is not None else _to_float4(target)
    c4 = _canvas4 if _canvas4 is not None else _to_float4(canvas)
    K = n_theta * n_rho
    gains = torch.empty(K, device=target.device, dtype=torch.float32)
    cand_lines = torch.empty((K, 5), device=target.device, dtype=torch.float32)

    eval_k, _ = _get_radon_kernels()
    block = (256, 1, 1)
    grid = ((K + 255) // 256, 1, 1)
    with _ext_stream():
        eval_k(
            grid,
            block,
            (
                cp.asarray(t4.detach()),
                cp.asarray(c4.detach()),
                cp.asarray(gains),
                cp.asarray(cand_lines),
                np.int32(H),
                np.int32(W),
                np.int32(n_theta),
                np.int32(n_rho),
                np.float32(width),
                np.float32(alpha),
                np.float32(theta_off),
                np.float32(u_off),
                np.int32(min_pixels),
            ),
        )
    return gains, cand_lines


@torch.no_grad()
def radon_greedy_fit(
    target: torch.Tensor,
    init_canvas: torch.Tensor,
    num_lines: int,
    width: float,
    alpha: float,
    n_theta: int = 128,
    n_rho: int = 256,
    min_pixels: int = 16,
    seed: int = 42,
    log_every: int = 1000,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Run exhaustive GPU Radon greedy line fitting."""
    assert target.is_cuda and init_canvas.is_cuda
    target = target.contiguous()
    init_canvas = init_canvas.contiguous()
    H, W, _ = target.shape
    t4 = _to_float4(target)
    c4 = _to_float4(init_canvas)

    rng = np.random.default_rng(seed)
    _, apply_k = _get_radon_kernels()
    apply_grid = ((W + 15) // 16, (H + 15) // 16, 1)
    apply_block = (16, 16, 1)

    chosen = torch.empty((num_lines, 5), device=target.device, dtype=torch.float32)
    t0 = time.perf_counter()

    for step in range(num_lines):
        th_off = float(rng.random())
        u_off = float(rng.random())
        gains, cand_lines = eval_radon_candidates(
            target,
            init_canvas,
            width=width,
            alpha=alpha,
            n_theta=n_theta,
            n_rho=n_rho,
            theta_off=th_off,
            u_off=u_off,
            min_pixels=min_pixels,
            _target4=t4,
            _canvas4=c4,
        )
        best_idx = int(torch.argmax(gains).item())
        best_line = cand_lines[best_idx]
        chosen[step] = best_line

        with _ext_stream():
            apply_k(
                apply_grid,
                apply_block,
                (
                    cp.asarray(c4),
                    cp.asarray(best_line),
                    np.int32(H),
                    np.int32(W),
                    np.float32(width),
                    np.float32(alpha),
                ),
            )

        if log_every > 0 and ((step + 1) % log_every == 0 or step + 1 == num_lines):
            mse = ((c4[..., :3] - target) ** 2).mean().item()
            psnr = -10.0 * math.log10(max(mse, 1e-12))
            elapsed = time.perf_counter() - t0
            print(f"  [RadonGreedy] step {step+1}/{num_lines} | PSNR={psnr:.2f} dB | {elapsed:.1f}s")

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # Verify canvas matches HardLineRenderer
    hard_check = hard_render_lines(init_canvas, chosen, width=width, alpha=alpha)
    max_diff = (c4[..., :3] - hard_check).abs().max().item()
    assert max_diff < 1e-4, f"RadonGreedy canvas diverges from HardLineRenderer: {max_diff}"
    return chosen, hard_check, elapsed


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = torch.device("cuda")
    H, W = 128, 96
    bg = torch.ones((H, W, 3), device=dev, dtype=torch.float32)
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, H, device=dev),
        torch.linspace(-1, 1, W, device=dev),
        indexing="ij",
    )
    tgt = torch.stack([
        0.5 + 0.4 * torch.sin(3.0 * xs),
        0.5 + 0.4 * torch.cos(3.0 * ys),
        torch.clamp(1.0 - (xs**2 + ys**2), 0.0, 1.0),
    ], dim=-1)
    lines, out, dt = radon_greedy_fit(tgt, bg, num_lines=200, width=1.6, alpha=0.08, log_every=100)
    print(f"Self-test passed in {dt:.2f}s, lines={lines.shape}")
