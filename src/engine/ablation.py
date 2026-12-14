import os
import torch

from export import (
    load_image_long_edge,
    make_comparison_grid,
    resolve_unique_dir,
    save_lines_json,
    save_png,
)
from engine.pipeline import run_recipe
from engine.types import Recipe


def run_ablation(
    img_path: str,
    recipes: list[Recipe],
    out_grid_path: str,
    long_edge: int = 512,
    save_prefix: str | None = None,
    out_dir: str | None = None,
    verify_init_canvas: bool = True,
    auto_number: bool = False,
) -> list[dict]:
    """Run multiple Recipes on the same image, save comparison grid, and print metrics table."""
    if out_dir and auto_number:
        orig_out_dir = out_dir
        out_dir = resolve_unique_dir(out_dir, overwrite=False)
        if os.path.normpath(os.path.abspath(os.path.dirname(out_grid_path))) == os.path.normpath(
            os.path.abspath(orig_out_dir)
        ):
            out_grid_path = os.path.join(out_dir, os.path.basename(out_grid_path))

    target = load_image_long_edge(img_path, long_edge=long_edge, device="cuda")
    H, W, _ = target.shape
    results = []
    panels = [(f"Target ({W}x{H})\nOrig Reference", target)]

    for rec in recipes:
        print(f"\n=== Running Recipe: {rec.name} on {os.path.basename(img_path)} ({W}x{H}) ===")
        rec_out_dir = os.path.join(out_dir, rec.name) if out_dir else None
        res = run_recipe(target, rec, verify_init_canvas=verify_init_canvas, out_dir=rec_out_dir)
        results.append(res)
        m = res["final_metrics"]
        st = res["stage_times"]
        panels.append(
            (
                f"{rec.name} | N={res['num_lines']} ({st['total']:.1f}s)\n"
                f"w={res['width']:.2f},a={res['alpha']:.3f} | P {m['psnr']:.2f} | FP {m['focus_psnr']:.2f}",
                res["final_img"],
            )
        )
        if save_prefix:
            save_png(f"{save_prefix}_{rec.name}.png", res["final_img"])
            save_lines_json(
                f"{save_prefix}_{rec.name}.json",
                res["lines"],
                W,
                H,
                res["width"],
                res["alpha"],
                tuple(float(x) for x in res.get("bg_rgb", rec.bg_rgb)),
            )

    make_comparison_grid(out_grid_path, panels, cols=min(4, len(panels)))
    print_ablation_table(os.path.basename(img_path), results)
    return results


def print_ablation_table(title: str, results: list[dict]):
    print(f"\n=== Ablation Summary: {title} ===")
    header = (
        f"{'Recipe':<20} | {'w':>4} | {'alpha':>5} | {'N':>6} | {'PSNR':>6} | {'SSIM':>6} | "
        f"{'EdgeL1':>6} | {'F-PSNR':>6} | {'Res(s)':>6} | {'Init(s)':>7} | {'Ref(s)':>6} | {'Tot(s)':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        name = r["recipe"].name
        fm = r["final_metrics"]
        st = r["stage_times"]
        print(
            f"{name:<20} | {r['width']:4.2f} | {r['alpha']:5.3f} | {r['num_lines']:6d} | "
            f"{fm['psnr']:6.2f} | {fm['ssim']:6.4f} | {fm['edge_l1']:6.4f} | {fm['focus_psnr']:6.2f} | "
            f"{st['config_resolver']:6.2f} | {st['initializer']:7.2f} | {st['refiners_total']:6.2f} | {st['total']:6.2f}"
        )
