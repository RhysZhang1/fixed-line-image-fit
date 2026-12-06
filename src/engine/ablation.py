import os
import torch

from export import load_image_long_edge, make_comparison_grid, save_lines_json, save_png
from engine.pipeline import run_recipe
from engine.types import Recipe


def run_ablation(
    img_path: str,
    recipes: list[Recipe],
    out_grid_path: str,
    long_edge: int = 512,
    save_prefix: str | None = None,
    verify_init_canvas: bool = True,
) -> list[dict]:
    """Run multiple Recipes on the same image, save comparison grid, and print metrics table."""
    target = load_image_long_edge(img_path, long_edge=long_edge, device="cuda")
    H, W, _ = target.shape
    results = []
    panels = [(f"Target ({W}x{H})\nOrig Reference", target)]

    for rec in recipes:
        print(f"\n=== Running Recipe: {rec.name} on {os.path.basename(img_path)} ({W}x{H}) ===")
        res = run_recipe(target, rec, verify_init_canvas=verify_init_canvas)
        results.append(res)
        m = res["final_metrics"]
        st = res["stage_times"]
        panels.append(
            (
                f"{rec.name} ({st['total']:.1f}s)\nPSNR {m['psnr']:.2f}dB | SSIM {m['ssim']:.3f}",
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
                rec.bg_rgb,
            )

    make_comparison_grid(out_grid_path, panels, cols=min(4, len(panels)))
    print_ablation_table(os.path.basename(img_path), results)
    return results


def print_ablation_table(title: str, results: list[dict]):
    print(f"\n=== Ablation Summary: {title} ===")
    header = (
        f"{'Recipe':<22} | {'PSNR':>6} | {'SSIM':>6} | {'L1':>6} | {'EdgeL1':>6} | "
        f"{'F-PSNR':>6} | {'InitPSNR':>8} | {'Init(s)':>7} | {'Ref(s)':>6} | {'Tot(s)':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        name = r["recipe"].name
        fm = r["final_metrics"]
        im = r["init_metrics"]
        st = r["stage_times"]
        print(
            f"{name:<22} | {fm['psnr']:6.2f} | {fm['ssim']:6.4f} | {fm['l1']:6.4f} | {fm['edge_l1']:6.4f} | "
            f"{fm['focus_psnr']:6.2f} | {im['psnr']:8.2f} | {st['initializer']:7.2f} | "
            f"{st['refiners_total']:6.2f} | {st['total']:6.2f}"
        )
