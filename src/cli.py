import argparse
import gc
import json
import os
import sys
import time

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image
import torch

import engine.plugins  # noqa: F401 - ensure all built-in plugins register
from engine.ablation import run_ablation
from engine.pipeline import run_recipe
from engine.registry import (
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


def _parse_bg(bg_str: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in bg_str.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--bg must be 'R,G,B' in [0,1], got {bg_str!r}")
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
            PluginSpec("dead_line_reseed", {"prune_ratio": 0.10}),
            PluginSpec("soft_joint", {"steps": 120, "eval_every": 60, "lr_geom": 0.001, "lr_rgb": 0.025}),
            PluginSpec("hard_color", {"steps": 150, "eval_every": 50}),
        ]
    if preset == "quality":
        return [
            PluginSpec("soft_joint", {"steps": 240, "eval_every": 80}),
            PluginSpec("dead_line_reseed", {"prune_ratio": 0.12}),
            PluginSpec("soft_joint", {"steps": 160, "eval_every": 80, "lr_geom": 0.001, "lr_rgb": 0.025}),
            PluginSpec("hard_color", {"steps": 180, "eval_every": 60}),
        ]
    raise ValueError(f"Unknown preset: {preset}")


def _base_losses() -> list[PluginSpec]:
    return [
        PluginSpec("charb_mse", {"weight": 1.0}),
        PluginSpec("sobel_edge", {"weight": 0.25}),
    ]


def cmd_list_plugins(_args):
    slots = [
        ("weight_map", WEIGHT_MAPS),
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


def _fit_single_image(img_path: str, out_dir: str, args) -> dict:
    stem = os.path.splitext(os.path.basename(img_path))[0]
    bg_rgb = _parse_bg(args.bg)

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
        config_resolver=PluginSpec(args.resolver),
        initializer=PluginSpec(args.initializer),
        stopper=PluginSpec(args.stopper),
        losses=_base_losses(),
        refiners=_get_preset_refiners(args.preset),
    )

    print(f"=== Fitting {img_path} (orig={orig_w}x{orig_h}, work={work_w}x{work_h}, preset={args.preset}) ===")
    res = run_recipe(target, recipe, out_dir=out_dir)
    fm = res["final_metrics"]
    st = res["stage_times"]
    print(
        f"[Done] out_dir={out_dir} | w={res['width']:.3f}, alpha={res['alpha']:.4f}, N={res['num_lines']} | "
        f"PSNR={fm['psnr']:.2f} dB | SSIM={fm['ssim']:.4f} | Focus-PSNR={fm['focus_psnr']:.2f} dB | "
        f"Total={st['total']:.2f}s"
    )

    exports: dict = {}
    if args.export_native:
        info = export_hires_from_lines(
            lines=res["lines"],
            src_w=work_w,
            src_h=work_h,
            src_line_width=res["width"],
            alpha=res["alpha"],
            bg_rgb=bg_rgb,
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
            bg_rgb=bg_rgb,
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
            batch_dir = os.path.join(base, "001") if args.overwrite else allocate_numbered_dir(base)
        else:
            batch_dir = resolve_unique_dir(args.out_dir, overwrite=args.overwrite)
        os.makedirs(batch_dir, exist_ok=True)

        print(f"=== Batch Fit: {len(images)} images from {args.image} -> {batch_dir} ===")
        digits = max(3, len(str(len(images))))
        t_batch0 = time.perf_counter()
        items: list[dict] = []
        succeeded = 0
        failed = 0

        for idx, img_path in enumerate(images, start=1):
            stem = os.path.splitext(os.path.basename(img_path))[0]
            item_out_dir = os.path.join(batch_dir, f"{idx:0{digits}d}_{stem}")
            print(f"\n[{idx}/{len(images)}] {img_path} -> {item_out_dir}")
            try:
                rec_item = _fit_single_image(img_path, item_out_dir, args)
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
                        "out_dir": item_out_dir,
                        "error": str(exc),
                    }
                )
                failed += 1
            finally:
                gc.collect()
                torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t_batch0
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

        print(
            f"\n=== Batch Summary ({succeeded}/{len(images)} succeeded, {failed} failed, {elapsed:.2f}s) ==="
        )
        print(f"Summary JSON: {summary_path}")
        for it in items:
            if it["status"] == "ok":
                m = it["metrics"]
                print(
                    f"  [OK]   {os.path.basename(it['input']):<20} -> {it['out_dir']} | "
                    f"N={it['num_lines']} | PSNR={m['psnr']:.2f} | SSIM={m['ssim']:.4f} | "
                    f"{it['stage_times']['total']:.2f}s"
                )
            else:
                print(f"  [FAIL] {os.path.basename(it['input']):<20} -> {it['error']}")
        if failed > 0:
            sys.exit(1)
        return

    stem = os.path.splitext(os.path.basename(args.image))[0]
    if args.out_dir is None:
        base = os.path.join("outputs", "runs", stem)
        out_dir = os.path.join(base, "001") if args.overwrite else allocate_numbered_dir(base)
    else:
        out_dir = resolve_unique_dir(args.out_dir, overwrite=args.overwrite)
    _fit_single_image(args.image, out_dir, args)


def _build_compare_recipe(tag: str, width: float, alpha: float, num_lines: int) -> Recipe:
    losses = _base_losses()
    balanced = _get_preset_refiners("balanced")
    if tag == "uniform":
        return Recipe(
            name="uniform",
            width=width,
            alpha=alpha,
            num_lines=num_lines,
            weight_map=PluginSpec("uniform"),
            config_resolver=PluginSpec("optical_auto"),
            stopper=PluginSpec("auto"),
            losses=losses,
            refiners=balanced,
        )
    if tag in ("focus_cv", "dinov3_focus", "radio_focus"):
        return Recipe(
            name=tag,
            width=width,
            alpha=alpha,
            num_lines=num_lines,
            weight_map=PluginSpec(tag),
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
    recipes = [_build_compare_recipe(r, args.width, args.alpha, args.num_lines) for r in args.recipes]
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fixed-Line Image Fit V2 Unified CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-plugins", help="List all registered 6-slot plugins")
    p_list.set_defaults(func=cmd_list_plugins)

    p_fit = sub.add_parser("fit", help="Fit an image or all images in a folder into ordered straight lines")
    p_fit.add_argument("image", help="Input image file or folder containing images")
    p_fit.add_argument("--out-dir", default=None, help="Output folder (default outputs/runs/<stem> or outputs/batch/<folder>)")
    p_fit.add_argument("-r", "--recursive", action="store_true", help="Recursively scan subfolders when input is a directory")
    p_fit.add_argument("--fail-fast", action="store_true", help="Stop batch processing immediately on first image error")
    p_fit.add_argument("--work-size", type=int, default=512, help="Working long-edge resolution (default 512)")
    p_fit.add_argument("--width", type=float, default=None, help="Fixed line width in work-size pixels (omit for auto)")
    p_fit.add_argument("--alpha", type=float, default=None, help="Fixed line opacity in (0,1] (omit for auto)")
    p_fit.add_argument("--num-lines", type=int, default=None, help="Fixed line count N (omit for auto early-stop)")
    p_fit.add_argument("--bg", default="1,1,1", help="Background RGB in [0,1], comma-separated (default 1,1,1)")
    p_fit.add_argument("--weight-map", default="dinov3_focus", help="WeightMap plugin name")
    p_fit.add_argument("--resolver", default="optical_auto", help="ConfigResolver plugin name")
    p_fit.add_argument("--initializer", default="radon_batch_nms", help="Initializer plugin name")
    p_fit.add_argument("--stopper", default="auto", help="Stopper plugin name")
    p_fit.add_argument("--preset", choices=["fast", "balanced", "quality"], default="balanced")
    p_fit.add_argument("--export-native", action="store_true", help="Also striped-render native original resolution PNG+JSON")
    p_fit.add_argument("--export-long-edge", type=int, default=None, help="Also striped-render target long-edge PNG+JSON")
    p_fit.add_argument("--strip-h", type=int, default=512, help="Strip height for high-res striped render")
    p_fit.add_argument("--overwrite", action="store_true", help="Overwrite existing output folder instead of auto-numbering")
    _add_video_args(p_fit)
    p_fit.set_defaults(func=cmd_fit)

    p_cmp = sub.add_parser("compare", help="Run multi-recipe comparison grid on one image")
    p_cmp.add_argument("image", help="Input image path")
    p_cmp.add_argument("--out-dir", default=None, help="Output folder (default outputs/compare/<stem>)")
    p_cmp.add_argument("--work-size", type=int, default=512)
    p_cmp.add_argument(
        "--recipes",
        nargs="+",
        choices=["uniform", "focus_cv", "dinov3_focus", "radio_focus", "auto", "fast", "balanced"],
        default=["uniform", "dinov3_focus", "auto"],
    )
    p_cmp.add_argument("--width", type=float, default=1.6)
    p_cmp.add_argument("--alpha", type=float, default=0.04)
    p_cmp.add_argument("--num-lines", type=int, default=20000)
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
