import argparse
import os
import sys

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image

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


def cmd_fit(args):
    stem = os.path.splitext(os.path.basename(args.image))[0]
    if args.out_dir is None:
        base = os.path.join("outputs", "runs", stem)
        out_dir = os.path.join(base, "001") if args.overwrite else allocate_numbered_dir(base)
    else:
        out_dir = resolve_unique_dir(args.out_dir, overwrite=args.overwrite)
    bg_rgb = _parse_bg(args.bg)

    with Image.open(args.image) as im:
        orig_w, orig_h = im.size

    target = load_image_long_edge(args.image, long_edge=args.work_size, device="cuda")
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

    print(f"=== Fitting {args.image} (orig={orig_w}x{orig_h}, work={work_w}x{work_h}, preset={args.preset}) ===")
    res = run_recipe(target, recipe, out_dir=out_dir)
    fm = res["final_metrics"]
    st = res["stage_times"]
    print(
        f"[Done] out_dir={out_dir} | w={res['width']:.3f}, alpha={res['alpha']:.4f}, N={res['num_lines']} | "
        f"PSNR={fm['psnr']:.2f} dB | SSIM={fm['ssim']:.4f} | Focus-PSNR={fm['focus_psnr']:.2f} dB | "
        f"Total={st['total']:.2f}s"
    )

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
        print(
            f"[Export:{edge}px] {info['dst_w']}x{info['dst_h']} | scaled_w={info['dst_line_width']:.3f} | "
            f"render={info['render_seconds']:.2f}s | save_png={info['save_seconds']:.2f}s"
        )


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


def cmd_replay(args):
    out_mp4 = resolve_unique_file(args.out_mp4, overwrite=args.overwrite)
    render_replay_mp4(
        json_path=args.lines_json,
        mp4_path=out_mp4,
        num_frames=args.num_frames,
        fps=args.fps,
    )
    print(f"[Replay] Saved offline progression video to {out_mp4}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fixed-Line Image Fit V2 Unified CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-plugins", help="List all registered 6-slot plugins")
    p_list.set_defaults(func=cmd_list_plugins)

    p_fit = sub.add_parser("fit", help="Fit an image into ordered straight lines")
    p_fit.add_argument("image", help="Input image path")
    p_fit.add_argument("--out-dir", default=None, help="Output folder (default outputs/runs/<stem>)")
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

    p_rep = sub.add_parser("replay", help="Offline optional drawing replay MP4 from lines.json")
    p_rep.add_argument("lines_json", help="Input lines.json path")
    p_rep.add_argument("--out-mp4", required=True, help="Output MP4 path")
    p_rep.add_argument("--num-frames", type=int, default=120)
    p_rep.add_argument("--fps", type=int, default=30)
    p_rep.add_argument("--overwrite", action="store_true", help="Overwrite existing MP4 instead of auto-numbering")
    p_rep.set_defaults(func=cmd_replay)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
