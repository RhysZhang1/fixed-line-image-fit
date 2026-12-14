import os
import sys

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch
from engine import PluginSpec, Recipe, run_ablation, run_recipe
from engine.registry import register_weight_map


@register_weight_map("_test_center_box")
def _test_center_box_wm(target: torch.Tensor, **kwargs) -> torch.Tensor:
    H, W, _ = target.shape
    w = torch.full((H, W), 0.2, device=target.device, dtype=torch.float32)
    w[H // 4 : (3 * H) // 4, W // 4 : (3 * W) // 4] = 5.0
    return w


def run_unit_tests():
    print("=== Running Phase 1 Unit Tests ===")
    torch.manual_seed(0)
    dev = torch.device("cuda")
    H, W = 128, 96
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, H, device=dev),
        torch.linspace(-1, 1, W, device=dev),
        indexing="ij",
    )
    tgt = torch.stack(
        [
            0.5 + 0.4 * torch.sin(4.0 * xs),
            0.5 + 0.4 * torch.cos(5.0 * ys),
            torch.clamp(1.0 - (xs ** 2 + ys ** 2), 0.0, 1.0),
        ],
        dim=-1,
    ).contiguous()

    for init_name in ["radon_exact", "radon_batch_nms", "radon_batch_nms_subpixel"]:
        rec = Recipe(
            name=f"test_{init_name}",
            width=1.6,
            alpha=0.06,
            num_lines=400,
            weight_map=PluginSpec("uniform"),
            initializer=PluginSpec(init_name, {"log_every": 0}),
            refiners=[PluginSpec("none")],
        )
        res = run_recipe(tgt, rec, verify_init_canvas=True)
        print(f"  [PASS] {init_name} matches HardLineRenderer (<1e-4) | PSNR={res['final_metrics']['psnr']:.2f} dB | {res['stage_times']['initializer']:.2f}s")

    # Verify non-uniform synthetic weight map improves focus_psnr in center box vs uniform
    rec_u = Recipe(
        name="test_wm_uniform",
        width=1.6,
        alpha=0.06,
        num_lines=400,
        weight_map=PluginSpec("uniform"),
        initializer=PluginSpec("radon_exact", {"log_every": 0}),
        refiners=[PluginSpec("none")],
    )
    rec_w = Recipe(
        name="test_wm_center",
        width=1.6,
        alpha=0.06,
        num_lines=400,
        weight_map=PluginSpec("_test_center_box"),
        initializer=PluginSpec("radon_exact", {"log_every": 0}),
        refiners=[PluginSpec("none")],
    )
    res_u = run_recipe(tgt, rec_u, verify_init_canvas=True)
    res_w = run_recipe(tgt, rec_w, verify_init_canvas=True)

    # Evaluate uniform output under the center-box weight map
    wm = res_w["weight_map"]
    wn = (wm / wm.mean()).unsqueeze(-1)
    import math
    fpsnr_u = -10.0 * math.log10(max((((res_u["final_img"] - tgt) ** 2) * wn).mean().item(), 1e-12))
    fpsnr_w = res_w["final_metrics"]["focus_psnr"]
    print(f"  [PASS] Weight map test: center Focus-PSNR uniform={fpsnr_u:.2f} dB vs weighted={fpsnr_w:.2f} dB")
    assert fpsnr_w > fpsnr_u, f"Expected weighted focus_psnr ({fpsnr_w}) > uniform ({fpsnr_u})"


def main():
    run_unit_tests()

    def make_recipes():
        return [
            Recipe(
                name="R1_exact",
                width=1.6,
                alpha=0.04,
                num_lines=20000,
                weight_map=PluginSpec("uniform"),
                initializer=PluginSpec("radon_exact", {"log_every": 5000}),
                refiners=[PluginSpec("soft_joint", {"steps": 400, "eval_every": 100})],
            ),
            Recipe(
                name="R2_batch_nms",
                width=1.6,
                alpha=0.04,
                num_lines=20000,
                weight_map=PluginSpec("uniform"),
                initializer=PluginSpec("radon_batch_nms", {"log_every": 5000}),
                refiners=[PluginSpec("soft_joint", {"steps": 400, "eval_every": 100})],
            ),
            Recipe(
                name="R3_batch_subpix",
                width=1.6,
                alpha=0.04,
                num_lines=20000,
                weight_map=PluginSpec("uniform"),
                initializer=PluginSpec("radon_batch_nms_subpixel", {"log_every": 5000}),
                refiners=[PluginSpec("soft_joint", {"steps": 400, "eval_every": 100})],
            ),
        ]

    res_ff = run_ablation(
        "example/流萤.jpg",
        make_recipes(),
        out_grid_path="outputs/phase1_流萤.png",
        long_edge=512,
        verify_init_canvas=True,
    )
    res_fn = run_ablation(
        "example/芙宁娜.jpg",
        make_recipes(),
        out_grid_path="outputs/phase1_芙宁娜.png",
        long_edge=512,
        verify_init_canvas=True,
    )

    for label, res_list in [("流萤", res_ff), ("芙宁娜", res_fn)]:
        t1 = res_list[0]["stage_times"]["initializer"]
        t2 = res_list[1]["stage_times"]["initializer"]
        t3 = res_list[2]["stage_times"]["initializer"]
        print(f"\n[{label}] Initializer speedup: R2_batch_nms = {t1 / t2:.2f}x ({t1:.2f}s -> {t2:.2f}s), "
              f"R3_batch_subpix = {t1 / t3:.2f}x ({t1:.2f}s -> {t3:.2f}s)")


if __name__ == "__main__":
    main()
