import argparse
import contextlib
import gc
import json
import os
import sys
import time

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import engine.plugins  # noqa: F401 - ensure all built-in plugins register
from renderer import hard_render_lines_striped, scale_lines_to_resolution
from engine.ablation import run_ablation
from engine.gpu_yield import GpuYieldConfig, GpuYieldController, release_gpu_memory_pools
from engine.pipeline import run_recipe
from engine.plugins.losses import offload_dinov2_loss_cache, restore_dinov2_loss_cache
from engine.plugins.weight_maps import (
    offload_weight_map_model_cache,
    restore_weight_map_model_cache,
    weight_map_model_cache,
)
from engine.registry import (
    BACKGROUNDS,
    CONFIG_RESOLVERS,
    INITIALIZERS,
    LOSSES,
    REFINERS,
    STOPPERS,
    WEIGHT_MAPS,
)
from engine.types import PluginSpec, Recipe
from export import (
    allocate_numbered_dir,
    export_hires_from_json,
    export_hires_from_lines,
    load_image_long_edge,
    render_replay_mp4,
    resolve_unique_dir,
    resolve_unique_file,
)


def _resolve_background_spec(args) -> tuple[PluginSpec, tuple[float, float, float]]:
    raw_bg = args.bg.strip()
    is_auto_str = raw_bg.lower() == "auto"
    bg_rgb = (1.0, 1.0, 1.0) if is_auto_str else _parse_bg_rgb(raw_bg)

    if getattr(args, "background", None) is not None:
        return PluginSpec(args.background), bg_rgb
    if getattr(args, "auto_bg", False) or is_auto_str:
        return PluginSpec("adaptive"), bg_rgb
    return PluginSpec("fixed"), bg_rgb


def _parse_bg_rgb(bg_str: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in bg_str.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--bg must be 'auto' or 'R,G,B' in [0,1], got {bg_str!r}")
    return (parts[0], parts[1], parts[2])


def _get_preset_refiners(preset: str) -> list[PluginSpec]:
    if preset == "fast":
        return [
            PluginSpec("soft_joint", {"steps": 120, "eval_every": 60}),
            PluginSpec("hard_color", {"steps": 80, "eval_every": 40}),
        ]
    if preset == "balanced":
        return [
            PluginSpec("soft_joint", {"steps": 180, "eval_every": 90}),
            PluginSpec("dead_line_reseed", {"prune_ratio": 0.10, "score_mode": "exact_mse"}),
            PluginSpec(
                "soft_joint",
                {
                    "steps": 120,
                    "eval_every": 60,
                    "tau_start_ratio": 0.09,
                    "tau_end_ratio": 0.035,
                    "lr_geom": 0.001,
                    "lr_rgb": 0.025,
                },
            ),
            PluginSpec("hard_color", {"steps": 150, "eval_every": 50}),
        ]
    if preset == "quality":
        return [
            PluginSpec("soft_joint", {"steps": 240, "eval_every": 80}),
            PluginSpec("dead_line_reseed", {"prune_ratio": 0.12, "score_mode": "exact_mse"}),
            PluginSpec(
                "soft_joint",
                {
                    "steps": 160,
                    "eval_every": 80,
                    "tau_start_ratio": 0.09,
                    "tau_end_ratio": 0.035,
                    "lr_geom": 0.001,
                    "lr_rgb": 0.025,
                },
            ),
            PluginSpec("hard_color", {"steps": 180, "eval_every": 60}),
        ]
    raise ValueError(f"Unknown preset: {preset}")


def _base_losses() -> list[PluginSpec]:
    return [
        PluginSpec("charb_mse", {"weight": 1.0}),
        PluginSpec("sobel_edge", {"weight": 0.25}),
    ]


def _get_warm_preset_refiners(preset: str, warm_reseed: float, initializer: str) -> list[PluginSpec]:
    steps_map = {
        "fast": (50, 40),
        "balanced": (80, 70),
        "quality": (120, 100),
    }
    if preset not in steps_map:
        raise ValueError(f"Unknown preset: {preset}")
    sj_steps, hc_steps = steps_map[preset]
    refs: list[PluginSpec] = []
    if warm_reseed > 0.0:
        refs.append(
            PluginSpec(
                "dead_line_reseed",
                {
                    "prune_ratio": float(warm_reseed),
                    "score_mode": "exact_mse",
                    "initializer": initializer,
                },
            )
        )
    refs.extend(
        [
            PluginSpec(
                "soft_joint",
                {
                    "steps": sj_steps,
                    "eval_every": sj_steps,
                    "tau_start_ratio": 0.10,
                    "tau_end_ratio": 0.035,
                    "lr_geom": 0.0012,
                    "lr_rgb": 0.025,
                },
            ),
            PluginSpec("hard_color", {"steps": hc_steps, "eval_every": hc_steps}),
        ]
    )
    return refs


@torch.no_grad()
def _render_final_frame_u8(
    res: dict,
    work_w: int,
    work_h: int,
    orig_w: int,
    orig_h: int,
    args,
) -> np.ndarray:
    """Render final uint8 RGB frame at native, target long-edge, or working resolution."""
    actual_bg_rgb = tuple(float(x) for x in res["bg_rgb"])
    if args.export_native:
        scaled, dst_lw = scale_lines_to_resolution(
            res["lines"], work_w, work_h, orig_w, orig_h, res["width"]
        )
        return hard_render_lines_striped(
            scaled,
            H=orig_h,
            W=orig_w,
            width=dst_lw,
            alpha=res["alpha"],
            bg_rgb=actual_bg_rgb,
            strip_h=args.strip_h,
        )
    if args.export_long_edge is not None:
        edge = int(args.export_long_edge)
        if work_w >= work_h:
            dst_w = edge
            dst_h = max(1, int(round(work_h * edge / work_w)))
        else:
            dst_h = edge
            dst_w = max(1, int(round(work_w * edge / work_h)))
        scaled, dst_lw = scale_lines_to_resolution(
            res["lines"], work_w, work_h, dst_w, dst_h, res["width"]
        )
        return hard_render_lines_striped(
            scaled,
            H=dst_h,
            W=dst_w,
            width=dst_lw,
            alpha=res["alpha"],
            bg_rgb=actual_bg_rgb,
            strip_h=args.strip_h,
        )
    return (torch.clamp(res["final_img"], 0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


def cmd_list_plugins(_args):
    slots = [
        ("weight_map", WEIGHT_MAPS),
        ("background", BACKGROUNDS),
        ("config_resolver", CONFIG_RESOLVERS),
        ("initializer", INITIALIZERS),
        ("stopper", STOPPERS),
        ("losses", LOSSES),
        ("refiners", REFINERS),
    ]
    print("=== Fixed-Line V2 Registered Plugins ===")
    for slot_name, reg in slots:
        print(f"  {slot_name:<16}: {', '.join(sorted(reg.keys()))}")


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def discover_images(input_dir: str, recursive: bool = False) -> list[str]:
    """Find non-hidden image files under input_dir sorted deterministically."""
    found: list[str] = []
    if not recursive:
        for name in sorted(os.listdir(input_dir)):
            if name.startswith("."):
                continue
            full = os.path.join(input_dir, name)
            if os.path.isfile(full) and os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                found.append(full)
        return found

    for root, dirnames, filenames in os.walk(input_dir):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                found.append(os.path.join(root, name))
    found.sort(key=lambda p: os.path.relpath(p, input_dir))
    return found


def _fit_single_image(
    img_path: str,
    out_dir: str | None,
    args,
    flat_out_png: str | None = None,
) -> dict:
    stem = os.path.splitext(os.path.basename(img_path))[0]
    bg_spec, bg_rgb = _resolve_background_spec(args)

    with Image.open(img_path) as im:
        orig_w, orig_h = im.size

    target = load_image_long_edge(img_path, long_edge=args.work_size, device="cuda")
    work_h, work_w, _ = target.shape

    recipe = Recipe(
        name=stem,
        width=args.width,
        alpha=args.alpha,
        num_lines=args.num_lines,
        bg_rgb=bg_rgb,
        weight_map=PluginSpec(args.weight_map),
        background=bg_spec,
        config_resolver=PluginSpec(args.resolver),
        initializer=PluginSpec(args.initializer),
        stopper=PluginSpec(args.stopper),
        losses=_base_losses(),
        refiners=_get_preset_refiners(args.preset),
    )

    print(f"=== Fitting {img_path} (orig={orig_w}x{orig_h}, work={work_w}x{work_h}, preset={args.preset}) ===")
    res = run_recipe(target, recipe, out_dir=None if flat_out_png is not None else out_dir)
    actual_bg_rgb = tuple(float(x) for x in res.get("bg_rgb", bg_rgb))
    fm = res["final_metrics"]
    st = res["stage_times"]
    dest_label = flat_out_png if flat_out_png is not None else out_dir
    print(
        f"[Done] out={dest_label} | w={res['width']:.3f}, alpha={res['alpha']:.4f}, N={res['num_lines']} | "
        f"PSNR={fm['psnr']:.2f} dB | SSIM={fm['ssim']:.4f} | Focus-PSNR={fm['focus_psnr']:.2f} dB | "
        f"Total={st['total']:.2f}s"
    )

    exports: dict = {}
    if flat_out_png is not None:
        parent = os.path.dirname(flat_out_png)
        if parent:
            os.makedirs(parent, exist_ok=True)
        arr_u8 = _render_final_frame_u8(res, work_w, work_h, orig_w, orig_h, args)
        Image.fromarray(arr_u8, mode="RGB").save(flat_out_png)
        return {
            "status": "ok",
            "input": img_path,
            "out_png": flat_out_png,
            "orig_size": [orig_w, orig_h],
            "work_size": [work_w, work_h],
            "out_size": [int(arr_u8.shape[1]), int(arr_u8.shape[0])],
            "width": float(res["width"]),
            "alpha": float(res["alpha"]),
            "num_lines": int(res["num_lines"]),
            "metrics": fm,
            "stage_times": st,
        }

    if args.export_native:
        info = export_hires_from_lines(
            lines=res["lines"],
            src_w=work_w,
            src_h=work_h,
            src_line_width=res["width"],
            alpha=res["alpha"],
            bg_rgb=actual_bg_rgb,
            dst_w=orig_w,
            dst_h=orig_h,
            out_png_path=os.path.join(out_dir, "result_native.png"),
            out_json_path=os.path.join(out_dir, "lines_native.json"),
            strip_h=args.strip_h,
        )
        exports["native"] = info
        print(
            f"[Export:native] {info['dst_w']}x{info['dst_h']} | scaled_w={info['dst_line_width']:.3f} | "
            f"render={info['render_seconds']:.2f}s | save_png={info['save_seconds']:.2f}s"
        )

    if args.export_long_edge is not None:
        edge = int(args.export_long_edge)
        if work_w >= work_h:
            dst_w = edge
            dst_h = max(1, int(round(work_h * edge / work_w)))
        else:
            dst_h = edge
            dst_w = max(1, int(round(work_w * edge / work_h)))
        info = export_hires_from_lines(
            lines=res["lines"],
            src_w=work_w,
            src_h=work_h,
            src_line_width=res["width"],
            alpha=res["alpha"],
            bg_rgb=actual_bg_rgb,
            dst_w=dst_w,
            dst_h=dst_h,
            out_png_path=os.path.join(out_dir, f"result_{edge}px.png"),
            out_json_path=os.path.join(out_dir, f"lines_{edge}px.json"),
            strip_h=args.strip_h,
        )
        exports[f"{edge}px"] = info
        print(
            f"[Export:{edge}px] {info['dst_w']}x{info['dst_h']} | scaled_w={info['dst_line_width']:.3f} | "
            f"render={info['render_seconds']:.2f}s | save_png={info['save_seconds']:.2f}s"
        )

    if args.video:
        t_v0 = time.perf_counter()
        json_path = os.path.join(out_dir, "lines.json")
        mp4_path = os.path.join(out_dir, "replay.mp4")
        render_replay_mp4(
            json_path=json_path,
            mp4_path=mp4_path,
            num_frames=args.video_frames,
            fps=args.video_fps,
        )
        dt_v = time.perf_counter() - t_v0
        exports["video"] = {
            "path": mp4_path,
            "num_frames": int(args.video_frames),
            "fps": int(args.video_fps),
            "seconds": round(dt_v, 3),
        }
        print(f"[Video] Saved {mp4_path} ({args.video_frames} frames @ {args.video_fps}fps, {dt_v:.2f}s)")

    item = {
        "status": "ok",
        "input": img_path,
        "out_dir": out_dir,
        "orig_size": [orig_w, orig_h],
        "work_size": [work_w, work_h],
        "width": float(res["width"]),
        "alpha": float(res["alpha"]),
        "num_lines": int(res["num_lines"]),
        "metrics": fm,
        "stage_times": st,
    }
    if exports:
        item["exports"] = exports
    return item


def cmd_fit(args):
    if not os.path.exists(args.image):
        print(f"[Error] Input path not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    if os.path.isdir(args.image):
        images = discover_images(args.image, recursive=args.recursive)
        if not images:
            print(f"[Error] No supported image files found under: {args.image}", file=sys.stderr)
            sys.exit(1)

        if args.out_dir is None:
            folder_name = os.path.basename(os.path.normpath(os.path.abspath(args.image)))
            base = os.path.join("outputs", "batch", folder_name)
            if args.flat:
                batch_dir = base if args.overwrite else resolve_unique_dir(base, overwrite=False)
            else:
                batch_dir = os.path.join(base, "001") if args.overwrite else allocate_numbered_dir(base)
        else:
            batch_dir = resolve_unique_dir(args.out_dir, overwrite=args.overwrite)
        os.makedirs(batch_dir, exist_ok=True)

        print(f"=== Batch Fit: {len(images)} images from {args.image} -> {batch_dir} (flat={args.flat}) ===")
        digits = max(3, len(str(len(images))))
        t_batch0 = time.perf_counter()
        items: list[dict] = []
        succeeded = 0
        failed = 0
        seen_flat_paths: set[str] = set()

        use_cache = len(images) > 1 and args.work_size <= 1024
        with weight_map_model_cache(enabled=use_cache):
            for idx, img_path in enumerate(images, start=1):
                stem = os.path.splitext(os.path.basename(img_path))[0]
                if args.flat:
                    cand = os.path.join(batch_dir, f"{stem}.png")
                    cand_abs = os.path.abspath(cand)
                    if cand_abs in seen_flat_paths:
                        flat_out_png = resolve_unique_file(cand, overwrite=False)
                    else:
                        flat_out_png = resolve_unique_file(cand, overwrite=args.overwrite)
                    seen_flat_paths.add(os.path.abspath(flat_out_png))
                    item_out_dir = batch_dir
                    print(f"\n[{idx}/{len(images)}] {img_path} -> {flat_out_png}")
                else:
                    flat_out_png = None
                    item_out_dir = os.path.join(batch_dir, f"{idx:0{digits}d}_{stem}")
                    print(f"\n[{idx}/{len(images)}] {img_path} -> {item_out_dir}")
                try:
                    rec_item = _fit_single_image(img_path, item_out_dir, args, flat_out_png=flat_out_png)
                    items.append(rec_item)
                    succeeded += 1
                except Exception as exc:
                    if args.fail_fast:
                        raise
                    print(f"[Error] Failed on {img_path}: {exc}", file=sys.stderr)
                    items.append(
                        {
                            "status": "failed",
                            "input": img_path,
                            "out_dir": flat_out_png or item_out_dir,
                            "error": str(exc),
                        }
                    )
                    failed += 1
                finally:
                    gc.collect()
                    torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t_batch0
        if not args.flat:
            summary = {
                "input_dir": args.image,
                "batch_dir": batch_dir,
                "recursive": bool(args.recursive),
                "total": len(images),
                "succeeded": succeeded,
                "failed": failed,
                "elapsed_seconds": round(elapsed, 3),
                "items": items,
            }
            summary_path = os.path.join(batch_dir, "summary.json")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"\nSummary JSON: {summary_path}")

        print(
            f"\n=== Batch Summary ({succeeded}/{len(images)} succeeded, {failed} failed, {elapsed:.2f}s) ==="
        )
        for it in items:
            if it["status"] == "ok":
                m = it["metrics"]
                dest = it.get("out_png") or it.get("out_dir")
                print(
                    f"  [OK]   {os.path.basename(it['input']):<20} -> {dest} | "
                    f"N={it['num_lines']} | PSNR={m['psnr']:.2f} | SSIM={m['ssim']:.4f} | "
                    f"{it['stage_times']['total']:.2f}s"
                )
            else:
                print(f"  [FAIL] {os.path.basename(it['input']):<20} -> {it['error']}")
        if failed > 0:
            sys.exit(1)
        return

    stem = os.path.splitext(os.path.basename(args.image))[0]
    if args.flat:
        flat_dir = args.out_dir if args.out_dir is not None else os.path.join("outputs", "runs")
        os.makedirs(flat_dir, exist_ok=True)
        flat_out_png = resolve_unique_file(os.path.join(flat_dir, f"{stem}.png"), overwrite=args.overwrite)
        _fit_single_image(args.image, None, args, flat_out_png=flat_out_png)
        return
    if args.out_dir is None:
        base = os.path.join("outputs", "runs", stem)
        out_dir = os.path.join(base, "001") if args.overwrite else allocate_numbered_dir(base)
    else:
        out_dir = resolve_unique_dir(args.out_dir, overwrite=args.overwrite)
    _fit_single_image(args.image, out_dir, args)


def _build_compare_recipe(
    tag: str,
    width: float,
    alpha: float,
    num_lines: int,
    auto_bg: bool = False,
) -> Recipe:
    losses = _base_losses()
    balanced = _get_preset_refiners("balanced")
    bg_spec = PluginSpec("adaptive") if auto_bg else PluginSpec("fixed")
    if tag == "uniform":
        return Recipe(
            name="uniform",
            width=width,
            alpha=alpha,
            num_lines=num_lines,
            weight_map=PluginSpec("uniform"),
            background=bg_spec,
            config_resolver=PluginSpec("optical_auto"),
            stopper=PluginSpec("auto"),
            losses=losses,
            refiners=balanced,
        )
    if tag in ("focus_cv", "dinov3_focus", "dinov3_clean_bg", "radio_focus"):
        return Recipe(
            name=tag,
            width=width,
            alpha=alpha,
            num_lines=num_lines,
            weight_map=PluginSpec(tag),
            background=bg_spec,
            config_resolver=PluginSpec("optical_auto"),
            stopper=PluginSpec("auto"),
            losses=losses,
            refiners=balanced,
        )
    if tag == "auto":
        return Recipe(
            name="auto",
            width=None,
            alpha=None,
            num_lines=None,
            weight_map=PluginSpec("dinov3_focus"),
            background=bg_spec,
            config_resolver=PluginSpec("optical_auto"),
            stopper=PluginSpec("auto"),
            losses=losses,
            refiners=balanced,
        )
    if tag == "bg_auto":
        return Recipe(
            name="bg_auto",
            width=width,
            alpha=alpha,
            num_lines=num_lines,
            weight_map=PluginSpec("dinov3_focus"),
            background=PluginSpec("adaptive"),
            config_resolver=PluginSpec("optical_auto"),
            stopper=PluginSpec("auto"),
            losses=losses,
            refiners=balanced,
        )
    if tag in ("fast", "balanced"):
        return Recipe(
            name=tag,
            width=width,
            alpha=alpha,
            num_lines=num_lines,
            weight_map=PluginSpec("dinov3_focus"),
            background=bg_spec,
            config_resolver=PluginSpec("optical_auto"),
            stopper=PluginSpec("auto"),
            losses=losses,
            refiners=_get_preset_refiners(tag),
        )
    raise ValueError(f"Unknown compare recipe: {tag}")


def cmd_compare(args):
    stem = os.path.splitext(os.path.basename(args.image))[0]
    if args.out_dir is None:
        base = os.path.join("outputs", "compare", stem)
        out_dir = os.path.join(base, "001") if args.overwrite else allocate_numbered_dir(base)
    else:
        out_dir = resolve_unique_dir(args.out_dir, overwrite=args.overwrite)
    recipes = [
        _build_compare_recipe(r, args.width, args.alpha, args.num_lines, auto_bg=args.auto_bg)
        for r in args.recipes
    ]
    run_ablation(
        img_path=args.image,
        recipes=recipes,
        out_grid_path=os.path.join(out_dir, "compare.png"),
        long_edge=args.work_size,
        out_dir=out_dir,
        verify_init_canvas=True,
    )
    if args.video:
        for rec in recipes:
            t_v0 = time.perf_counter()
            rec_dir = os.path.join(out_dir, rec.name)
            json_path = os.path.join(rec_dir, "lines.json")
            mp4_path = os.path.join(rec_dir, "replay.mp4")
            render_replay_mp4(
                json_path=json_path,
                mp4_path=mp4_path,
                num_frames=args.video_frames,
                fps=args.video_fps,
            )
            dt_v = time.perf_counter() - t_v0
            print(f"[Video] Saved {mp4_path} ({args.video_frames} frames @ {args.video_fps}fps, {dt_v:.2f}s)")


def _read_exact(stream, n: int) -> bytes:
    """Read exactly n bytes from a binary stream, returning b'' on clean EOF at byte 0."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            if got == 0:
                return b""
            raise EOFError(f"Unexpected EOF in pipe stream: expected {n} bytes, got {got}")
        m = len(chunk)
        view[got : got + m] = chunk
        got += m
    return bytes(buf)


def _read_ppm_token(stream, stop_on_single_ws: bool = False) -> bytes:
    ws = b" \t\r\n"
    ch = stream.read(1)
    while ch:
        if ch in ws:
            ch = stream.read(1)
            continue
        if ch == b"#":
            while ch and ch != b"\n":
                ch = stream.read(1)
            ch = stream.read(1)
            continue
        break
    if not ch:
        return b""
    tok = bytearray(ch)
    while True:
        nxt = stream.read(1)
        if not nxt or nxt in ws:
            if stop_on_single_ws and not nxt:
                raise EOFError("Truncated PPM header before raster payload")
            break
        tok.extend(nxt)
    return bytes(tok)


def _read_ppm_frame(stream) -> np.ndarray | None:
    """Read one binary Netpbm P6/P5 frame from stream; return None on clean EOF."""
    magic = _read_ppm_token(stream, stop_on_single_ws=False)
    if not magic:
        return None
    if magic.startswith(b"\x89PNG") or magic.startswith(b"BM"):
        raise ValueError(
            "Input stream looks like PNG/BMP. Use ffmpeg `-f image2pipe -vcodec ppm -` "
            "or `--pipe-format raw24 --in-size WxH`."
        )
    if magic not in (b"P6", b"P5"):
        raise ValueError(f"Unsupported Netpbm magic {magic!r}; expected b'P6' or b'P5'.")
    w_tok = _read_ppm_token(stream, stop_on_single_ws=False)
    h_tok = _read_ppm_token(stream, stop_on_single_ws=False)
    max_tok = _read_ppm_token(stream, stop_on_single_ws=True)
    if not w_tok or not h_tok or not max_tok:
        raise EOFError("Truncated PPM header in pipe stream.")
    W = int(w_tok)
    H = int(h_tok)
    maxval = int(max_tok)
    if W <= 0 or H <= 0 or maxval != 255:
        raise ValueError(f"Unsupported PPM dimensions/maxval: {W}x{H}, maxval={maxval} (expected 255).")
    channels = 3 if magic == b"P6" else 1
    nbytes = W * H * channels
    raw = _read_exact(stream, nbytes)
    if len(raw) != nbytes:
        raise EOFError(f"Unexpected EOF reading PPM frame payload ({len(raw)}/{nbytes} bytes).")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(H, W, channels)
    if channels == 1:
        arr = np.repeat(arr, 3, axis=2)
    return np.ascontiguousarray(arr)


def _write_ppm_frame(stream, arr_u8: np.ndarray):
    H, W, _ = arr_u8.shape
    header = f"P6\n{W} {H}\n255\n".encode("ascii")
    stream.write(header)
    stream.write(np.ascontiguousarray(arr_u8).tobytes())
    stream.flush()


def _parse_in_size(size_str: str | None) -> tuple[int, int]:
    if not size_str or "x" not in size_str.lower():
        raise ValueError("--in-size WxH (e.g. 1920x1080) is required when --pipe-format raw24.")
    parts = size_str.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid --in-size {size_str!r}; expected WxH.")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid --in-size {size_str!r}; dimensions must be > 0.")
    return w, h


@torch.no_grad()
def _frame_u8_to_work_tensor(arr_u8: np.ndarray, long_edge: int, device: str = "cuda") -> torch.Tensor:
    orig_h, orig_w, _ = arr_u8.shape
    if orig_w >= orig_h:
        work_w = int(long_edge)
        work_h = max(1, int(round(orig_h * long_edge / orig_w)))
    else:
        work_h = int(long_edge)
        work_w = max(1, int(round(orig_w * long_edge / orig_h)))
    t = torch.from_numpy(np.array(arr_u8, dtype=np.uint8, copy=True)).to(device=device, dtype=torch.float32) / 255.0
    if work_w == orig_w and work_h == orig_h:
        return t.contiguous()
    t_nchw = t.permute(2, 0, 1).unsqueeze(0)
    resized = F.interpolate(
        t_nchw,
        size=(work_h, work_w),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return resized.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).contiguous()


def cmd_pipe(args):
    in_stream = sys.stdin.buffer
    out_stream = sys.stdout.buffer
    bg_spec, bg_rgb = _resolve_background_spec(args)

    raw_wh = _parse_in_size(args.in_size) if args.pipe_format == "raw24" else None
    dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    yield_cfg = GpuYieldConfig(
        enabled=bool(args.gpu_yield),
        util_threshold=float(args.gpu_yield_util),
        vram_threshold=float(args.gpu_yield_vram),
        poll_interval=float(args.gpu_yield_poll),
        resume_cooldown=float(args.gpu_yield_cooldown),
        device_index=dev_idx,
    )

    with contextlib.redirect_stdout(sys.stderr):
        yield_ctrl = GpuYieldController(yield_cfg)
        yield_desc = (
            f"enabled(util>={yield_cfg.util_threshold:.0f}%,vram>={yield_cfg.vram_threshold:g},"
            f"poll={yield_cfg.poll_interval:.1f}s,cooldown={yield_cfg.resume_cooldown:.1f}s)"
            if yield_cfg.enabled
            else "disabled"
        )
        print(
            f"[Pipe] Started (format={args.pipe_format}, work_size={args.work_size}, preset={args.preset}, "
            f"scene_cut={args.scene_cut}, warm_reseed={args.warm_reseed}, "
            f"export_native={args.export_native}, export_long_edge={args.export_long_edge}, "
            f"gpu_yield={yield_desc})"
        )
        prev_target: torch.Tensor | None = None
        prev_lines: torch.Tensor | None = None
        prev_out_u8: np.ndarray | None = None
        prev_orig_size: tuple[int, int] | None = None
        shot_width: float | None = None
        shot_alpha: float | None = None
        shot_bg_rgb: tuple[float, float, float] = bg_rgb

        def _offload_to_cpu() -> None:
            nonlocal prev_target, prev_lines
            if prev_target is not None and prev_target.device.type != "cpu":
                prev_target = prev_target.detach().to("cpu")
            if prev_lines is not None and prev_lines.device.type != "cpu":
                prev_lines = prev_lines.detach().to("cpu")
            offload_weight_map_model_cache()
            offload_dinov2_loss_cache()
            release_gpu_memory_pools()

        def _restore_to_cuda() -> None:
            nonlocal prev_target, prev_lines
            cuda_dev = f"cuda:{dev_idx}" if torch.cuda.is_available() else "cuda"
            restore_weight_map_model_cache(cuda_dev)
            restore_dinov2_loss_cache(cuda_dev)
            if prev_target is not None and prev_target.device.type != "cuda":
                prev_target = prev_target.to(cuda_dev, non_blocking=False).contiguous()
            if prev_lines is not None and prev_lines.device.type != "cuda":
                prev_lines = prev_lines.to(cuda_dev, non_blocking=False).contiguous()

        frame_idx = 0
        has_cuda_activity = False
        t_stream0 = time.perf_counter()

        try:
            with weight_map_model_cache(enabled=(args.work_size <= 1024)):
                while True:
                    if args.pipe_format == "ppm":
                        arr_in = _read_ppm_frame(in_stream)
                    else:
                        in_w, in_h = raw_wh
                        nbytes = in_w * in_h * 3
                        raw = _read_exact(in_stream, nbytes)
                        if not raw:
                            arr_in = None
                        elif len(raw) != nbytes:
                            raise EOFError(f"Unexpected EOF reading raw24 frame ({len(raw)}/{nbytes} bytes).")
                        else:
                            arr_in = np.frombuffer(raw, dtype=np.uint8).reshape(in_h, in_w, 3)

                    if arr_in is None:
                        break

                    yield_ctrl.wait_if_busy(
                        frame_idx=frame_idx,
                        offload_cb=_offload_to_cpu,
                        restore_cb=_restore_to_cuda,
                        has_cuda_activity=has_cuda_activity,
                    )

                    t_f0 = time.perf_counter()
                    orig_h, orig_w, _ = arr_in.shape
                    target = _frame_u8_to_work_tensor(arr_in, long_edge=args.work_size, device="cuda")
                    work_h, work_w, _ = target.shape

                    if prev_target is not None and prev_target.shape == target.shape:
                        diff_l1 = float((target - prev_target).abs().mean().item())
                    else:
                        diff_l1 = 1.0

                    if (
                        prev_out_u8 is not None
                        and prev_orig_size == (orig_w, orig_h)
                        and args.scene_cut > 0.0
                        and diff_l1 < args.static_eps
                    ):
                        arr_out = prev_out_u8
                        dt_f = time.perf_counter() - t_f0
                        print(
                            f"[Pipe] frame {frame_idx:04d} | STATIC reuse (diff={diff_l1:.5f}) | "
                            f"out={arr_out.shape[1]}x{arr_out.shape[0]} | {dt_f:.3f}s"
                        )
                    elif (
                        prev_lines is None
                        or prev_target is None
                        or prev_target.shape != target.shape
                        or args.scene_cut <= 0.0
                        or diff_l1 >= args.scene_cut
                    ):
                        recipe = Recipe(
                            name=f"pipe_f{frame_idx:04d}",
                            width=args.width,
                            alpha=args.alpha,
                            num_lines=args.num_lines,
                            bg_rgb=bg_rgb,
                            weight_map=PluginSpec(args.weight_map),
                            background=bg_spec,
                            config_resolver=PluginSpec(args.resolver),
                            initializer=PluginSpec(args.initializer),
                            stopper=PluginSpec(args.stopper),
                            losses=_base_losses(),
                            refiners=_get_preset_refiners(args.preset),
                        )
                        res = run_recipe(target, recipe, out_dir=None)
                        prev_target = target.detach().clone()
                        prev_lines = res["lines"].detach().clone()
                        shot_width = float(res["width"])
                        shot_alpha = float(res["alpha"])
                        shot_bg_rgb = tuple(float(x) for x in res["bg_rgb"])

                        arr_out = _render_final_frame_u8(res, work_w, work_h, orig_w, orig_h, args)
                        prev_out_u8 = arr_out
                        prev_orig_size = (orig_w, orig_h)
                        dt_f = time.perf_counter() - t_f0
                        print(
                            f"[Pipe] frame {frame_idx:04d} | FULL (diff={diff_l1:.4f}) | "
                            f"out={arr_out.shape[1]}x{arr_out.shape[0]} | N={res['num_lines']} | "
                            f"PSNR={res['final_metrics']['psnr']:.2f} dB | {dt_f:.2f}s"
                        )
                        res = None
                    else:
                        warm_recipe = Recipe(
                            name=f"pipe_w{frame_idx:04d}",
                            width=shot_width,
                            alpha=shot_alpha,
                            num_lines=int(prev_lines.shape[0]),
                            bg_rgb=shot_bg_rgb,
                            weight_map=PluginSpec(args.weight_map),
                            background=PluginSpec("fixed"),
                            config_resolver=PluginSpec("fixed"),
                            initializer=PluginSpec("inherit", {"lines": prev_lines}),
                            stopper=PluginSpec("fixed_n"),
                            losses=_base_losses(),
                            refiners=_get_warm_preset_refiners(
                                args.preset, warm_reseed=args.warm_reseed, initializer=args.initializer
                            ),
                        )
                        res = run_recipe(target, warm_recipe, out_dir=None)
                        prev_target = target.detach().clone()
                        prev_lines = res["lines"].detach().clone()

                        arr_out = _render_final_frame_u8(res, work_w, work_h, orig_w, orig_h, args)
                        prev_out_u8 = arr_out
                        prev_orig_size = (orig_w, orig_h)
                        dt_f = time.perf_counter() - t_f0
                        print(
                            f"[Pipe] frame {frame_idx:04d} | WARM (diff={diff_l1:.4f}) | "
                            f"out={arr_out.shape[1]}x{arr_out.shape[0]} | N={res['num_lines']} | "
                            f"PSNR={res['final_metrics']['psnr']:.2f} dB | {dt_f:.2f}s"
                        )
                        res = None

                    target = None
                    has_cuda_activity = True

                    if args.pipe_format == "ppm":
                        _write_ppm_frame(out_stream, arr_out)
                    else:
                        out_stream.write(np.ascontiguousarray(arr_out).tobytes())
                        out_stream.flush()

                    frame_idx += 1
        except BrokenPipeError:
            print(f"[Pipe] Downstream closed pipe cleanly after {frame_idx} frames.")
            return
        finally:
            yield_ctrl.close()

        total_s = time.perf_counter() - t_stream0
        fps_avg = (frame_idx / total_s) if total_s > 0 else 0.0
        print(f"[Pipe] Completed {frame_idx} frames in {total_s:.2f}s ({fps_avg:.2f} fps)")


def cmd_export_hires(args):
    out_png = resolve_unique_file(args.out_png, overwrite=args.overwrite)
    out_json = resolve_unique_file(args.out_json, overwrite=args.overwrite) if args.out_json else None
    info = export_hires_from_json(
        json_path=args.lines_json,
        out_png_path=out_png,
        dst_w=args.width,
        dst_h=args.height,
        ref_image=args.ref_image,
        scale=args.scale,
        out_json_path=out_json,
        strip_h=args.strip_h,
    )
    print(
        f"[ExportHires] {info['src_w']}x{info['src_h']} -> {info['dst_w']}x{info['dst_h']} | "
        f"N={info['num_lines']} | scaled_line_width={info['dst_line_width']:.4f} | "
        f"render={info['render_seconds']:.2f}s | save_png={info['save_seconds']:.2f}s | out={out_png}"
    )


def _add_video_args(subparser: argparse.ArgumentParser):
    subparser.add_argument(
        "--video",
        action="store_true",
        help="After fitting, render drawing progression video replay.mp4 in the same output folder (off by default)",
    )
    subparser.add_argument(
        "--video-frames",
        type=int,
        default=120,
        help="Number of frames for --video (default 120)",
    )
    subparser.add_argument(
        "--video-fps",
        type=int,
        default=30,
        help="FPS for --video (default 30)",
    )


def _add_common_fit_args(subparser: argparse.ArgumentParser, for_pipe: bool = False):
    subparser.add_argument("--work-size", type=int, default=512, help="Working long-edge resolution (default 512)")
    subparser.add_argument("--width", type=float, default=None, help="Fixed line width in work-size pixels (omit for auto)")
    subparser.add_argument("--alpha", type=float, default=None, help="Fixed line opacity in (0,1] (omit for auto)")
    subparser.add_argument("--num-lines", type=int, default=None, help="Fixed line count N (omit for auto early-stop)")
    subparser.add_argument("--bg", default="1,1,1", help="Fixed background RGB 'R,G,B' in [0,1], or 'auto' shorthand (default 1,1,1)")
    subparser.add_argument("--auto-bg", action="store_true", help="Enable optional adaptive background color module (off by default)")
    subparser.add_argument("--background", default=None, help="Background plugin name (fixed, adaptive, median); defaults to fixed unless --auto-bg or --bg auto")
    subparser.add_argument("--weight-map", default="dinov3_focus", help="WeightMap plugin name")
    subparser.add_argument("--resolver", default="optical_auto", help="ConfigResolver plugin name")
    subparser.add_argument("--initializer", default="radon_batch_nms", help="Initializer plugin name")
    subparser.add_argument("--stopper", default="auto", help="Stopper plugin name")
    subparser.add_argument("--preset", choices=["fast", "balanced", "quality"], default="balanced")
    if for_pipe:
        subparser.add_argument("--export-native", action="store_true", help="Return original input resolution frames instead of work-size frames")
        subparser.add_argument("--export-long-edge", type=int, default=None, help="Return target long-edge frames instead of work-size frames")
    else:
        subparser.add_argument("--export-native", action="store_true", help="Also striped-render native original resolution PNG+JSON")
        subparser.add_argument("--export-long-edge", type=int, default=None, help="Also striped-render target long-edge PNG+JSON")
    subparser.add_argument("--strip-h", type=int, default=512, help="Strip height for high-res striped render")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fixed-Line Image Fit V2 Unified CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-plugins", help="List all registered 7-slot plugins")
    p_list.set_defaults(func=cmd_list_plugins)

    p_fit = sub.add_parser("fit", help="Fit an image or all images in a folder into ordered straight lines")
    p_fit.add_argument("image", help="Input image file or folder containing images")
    p_fit.add_argument("--out-dir", default=None, help="Output folder (default outputs/runs/<stem> or outputs/batch/<folder>)")
    p_fit.add_argument("-r", "--recursive", action="store_true", help="Recursively scan subfolders when input is a directory")
    p_fit.add_argument("--flat", action="store_true", help="Flat image-only output: place a single final <stem>.png per image in one folder without subfolders, JSON, or weight maps (off by default)")
    p_fit.add_argument("--fail-fast", action="store_true", help="Stop batch processing immediately on first image error")
    _add_common_fit_args(p_fit, for_pipe=False)
    p_fit.add_argument("--overwrite", action="store_true", help="Overwrite existing output folder instead of auto-numbering")
    _add_video_args(p_fit)
    p_fit.set_defaults(func=cmd_fit)

    pipe_epilog = """Examples (using external ffmpeg for video demux/mux):
  # 1. Native resolution + audio pass-through (recommended PPM stream, auto-detects dimensions):
  ffmpeg -i input.mp4 -f image2pipe -vcodec ppm - \\
    | uv run string-fit pipe --export-native --auto-bg --preset balanced \\
    | ffmpeg -y -f image2pipe -vcodec ppm -framerate 24 -i - -i input.mp4 \\
        -map 0:v:0 -map 1:a? -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" \\
        -c:v libx264 -pix_fmt yuv420p -c:a copy output.mp4

  # 2. Fast working-resolution preview (omit --export-native to output --work-size frames):
  ffmpeg -i input.mp4 -f image2pipe -vcodec ppm - \\
    | uv run string-fit pipe --work-size 512 --preset fast \\
    | ffmpeg -y -f image2pipe -vcodec ppm -framerate 24 -i - \\
        -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" -c:v libx264 -pix_fmt yuv420p preview.mp4

  # 3. Force full recompute on every frame (disable temporal warm-start):
  ... | uv run string-fit pipe --scene-cut 0 --export-native | ...

  # 4. Auto-yield GPU between completed frames when another high-load GPU task appears:
  ... | uv run string-fit pipe --export-native --gpu-yield | ...

  # 5. Raw RGB24 stream mode (must specify input --in-size WxH):
  ffmpeg -i input.mp4 -f rawvideo -pix_fmt rgb24 - \\
    | uv run string-fit pipe --pipe-format raw24 --in-size 1280x720 --export-native \\
    | ffmpeg -y -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i - -c:v libx264 -pix_fmt yuv420p out.mp4
"""
    p_pipe = sub.add_parser(
        "pipe",
        help="Read PPM/raw24 frames from stdin and stream rendered frames to stdout (logs go to stderr)",
        epilog=pipe_epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_common_fit_args(p_pipe, for_pipe=True)
    p_pipe.add_argument(
        "--scene-cut",
        type=float,
        default=0.08,
        help="Mean pixel L1 diff threshold in [0,1] to trigger full recompute; frames below threshold inherit previous lines and fine-tune (0 = recompute every frame, default 0.08)",
    )
    p_pipe.add_argument(
        "--warm-reseed",
        type=float,
        default=0.12,
        help="Fraction of lines pruned & re-seeded via exact_mse on inherited frames (default 0.12)",
    )
    p_pipe.add_argument(
        "--static-eps",
        type=float,
        default=1e-4,
        help="Mean pixel L1 diff below which duplicate/hold frames reuse the previous rendered frame directly (default 1e-4)",
    )
    p_pipe.add_argument("--pipe-format", choices=["ppm", "raw24"], default="ppm", help="Binary stream format (default ppm)")
    p_pipe.add_argument("--in-size", default=None, help="Input WxH required only when --pipe-format raw24 (e.g. 1920x1080)")
    p_pipe.add_argument(
        "--gpu-yield",
        action="store_true",
        help="Between completed frames, automatically pause if another GPU process hits high load, offload GPU cache/state to CPU RAM only when other-process VRAM exceeds threshold, and auto-resume when idle (off by default)",
    )
    p_pipe.add_argument(
        "--gpu-yield-util",
        type=float,
        default=35.0,
        help="Other-process GPU utilization %% threshold to trigger inter-frame pause (default 35.0)",
    )
    p_pipe.add_argument(
        "--gpu-yield-vram",
        type=float,
        default=0.45,
        help="Other-process VRAM threshold to offload state to CPU RAM: <=1.0 means fraction of total VRAM, >1.0 means MiB (default 0.45)",
    )
    p_pipe.add_argument(
        "--gpu-yield-poll",
        type=float,
        default=2.0,
        help="Polling interval in seconds while paused for GPU yield (default 2.0)",
    )
    p_pipe.add_argument(
        "--gpu-yield-cooldown",
        type=float,
        default=4.0,
        help="Consecutive idle seconds required before restoring GPU state and resuming (default 4.0)",
    )
    p_pipe.set_defaults(func=cmd_pipe)

    p_cmp = sub.add_parser("compare", help="Run multi-recipe comparison grid on one image")
    p_cmp.add_argument("image", help="Input image path")
    p_cmp.add_argument("--out-dir", default=None, help="Output folder (default outputs/compare/<stem>)")
    p_cmp.add_argument("--work-size", type=int, default=512)
    p_cmp.add_argument(
        "--recipes",
        nargs="+",
        choices=["uniform", "focus_cv", "dinov3_focus", "dinov3_clean_bg", "radio_focus", "auto", "bg_auto", "fast", "balanced"],
        default=["uniform", "dinov3_focus", "auto"],
    )
    p_cmp.add_argument("--width", type=float, default=1.6)
    p_cmp.add_argument("--alpha", type=float, default=0.04)
    p_cmp.add_argument("--num-lines", type=int, default=20000)
    p_cmp.add_argument("--auto-bg", action="store_true", help="Enable adaptive background module across compare recipes")
    p_cmp.add_argument("--overwrite", action="store_true", help="Overwrite existing output folder instead of auto-numbering")
    _add_video_args(p_cmp)
    p_cmp.set_defaults(func=cmd_compare)

    p_exp = sub.add_parser("export-hires", help="Losslessly render saved lines.json at higher resolution")
    p_exp.add_argument("lines_json", help="Input lines.json path")
    p_exp.add_argument("--out-png", required=True, help="Output PNG path")
    p_exp.add_argument("--out-json", default=None, help="Optional scaled JSON output path")
    p_exp.add_argument("--ref-image", default=None, help="Reference image whose dimensions are matched")
    p_exp.add_argument("--width", type=int, default=None, help="Target output width")
    p_exp.add_argument("--height", type=int, default=None, help="Target output height")
    p_exp.add_argument("--scale", type=float, default=None, help="Uniform resolution scale factor")
    p_exp.add_argument("--strip-h", type=int, default=512, help="Strip height (default 512)")
    p_exp.add_argument("--overwrite", action="store_true", help="Overwrite existing output file instead of auto-numbering")
    p_exp.set_defaults(func=cmd_export_hires)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
