import json
import math
import os
import sys

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

import renderer
from engine import PluginSpec, Recipe, run_recipe
from engine.plugins.weight_maps import _gaussian_blur_2d, weight_map_model_cache
from engine.registry import get_weight_map
from export import (
    compute_sobel_edge_l1,
    compute_ssim,
    load_image_long_edge,
    make_comparison_grid,
)


def run_unit_tests():
    print("=== Phase 6 Deterministic Unit Tests ===")
    renderer._run_self_tests()

    # Check dinov3_focus determinism (after replacing randomized pca_lowrank with SVD)
    t_ff = load_image_long_edge("example/流萤.jpg", long_edge=256, device="cuda")
    wm_fn = get_weight_map("dinov3_focus")
    with weight_map_model_cache(enabled=True):
        wm1 = wm_fn(t_ff)
        wm2 = wm_fn(t_ff)
    wm_diff = float((wm1 - wm2).abs().max().item())
    print(f"  [PASS] dinov3_focus determinism check: max_abs_diff={wm_diff:.2e}")
    assert wm_diff == 0.0, f"dinov3_focus is non-deterministic: {wm_diff}"

    # Verify default Recipe keeps background fixed=(1,1,1)
    default_rec = Recipe(name="default_chk")
    assert default_rec.background.name == "fixed" and default_rec.bg_rgb == (1.0, 1.0, 1.0)

    # Test adaptive background plugin + JSON roundtrip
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
            0.12 + 0.30 * torch.sin(3.0 * xs).clamp_min(0.0),
            0.10 + 0.25 * torch.cos(4.0 * ys).clamp_min(0.0),
            0.16 * torch.clamp(1.0 - (xs ** 2 + ys ** 2), 0.0, 1.0),
        ],
        dim=-1,
    ).contiguous()

    out_dir = "outputs/phase6/_unit_test"
    rec = Recipe(
        name="unit_p6_bg",
        width=1.6,
        alpha=0.06,
        num_lines=400,
        background=PluginSpec("adaptive"),
        weight_map=PluginSpec("focus_cv", {"flat_floor": 0.95}),
        initializer=PluginSpec("radon_fine", {"log_every": 0}),
        refiners=[
            PluginSpec("soft_joint", {"steps": 40, "eval_every": 40}),
            PluginSpec("dead_line_reseed", {"prune_ratio": 0.10, "score_mode": "exact_mse", "initializer": "radon_fine"}),
            PluginSpec("hard_color", {"steps": 30, "eval_every": 30}),
        ],
    )
    res = run_recipe(tgt, rec, verify_init_canvas=True, out_dir=out_dir)
    json_path = os.path.join(out_dir, "lines.json")
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["num_lines"] == 400
    init_c = (
        torch.tensor(payload["bg_rgb"], device=dev, dtype=torch.float32)
        .view(1, 1, 3)
        .expand(H, W, 3)
        .contiguous()
    )
    rebuilt = renderer.hard_render_lines(
        init_c,
        torch.tensor(payload["lines"], device=dev, dtype=torch.float32),
        width=float(payload["line_width"]),
        alpha=float(payload["alpha"]),
    )
    max_diff = float((rebuilt - res["final_img"]).abs().max().item())
    print(f"  [PASS] Adaptive background + JSON roundtrip: max_abs_diff={max_diff:.3e}, bg_rgb={payload['bg_rgb']}")
    assert max_diff < 1e-5, f"Roundtrip mismatch: {max_diff}"


@torch.no_grad()
def build_eval_masks(target_hwc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build fixed objective SubjMask (DINOv3 > median) and FlatBgMask (!SubjMask & local_std < 0.035)."""
    wm_fn = get_weight_map("dinov3_focus")
    wm = wm_fn(target_hwc)
    subj_mask = wm > wm.median()

    mean_rgb = torch.stack([_gaussian_blur_2d(target_hwc[..., c], sigma=3.5) for c in range(3)], dim=-1)
    var_hw = _gaussian_blur_2d(((target_hwc - mean_rgb) ** 2).mean(dim=-1), sigma=3.5)
    std_hw = torch.sqrt(var_hw + 1e-8)
    flat_bg_mask = (~subj_mask) & (std_hw < 0.035)
    return subj_mask, flat_bg_mask


@torch.no_grad()
def eval_fixed_masks(pred_hwc: torch.Tensor, target_hwc: torch.Tensor, subj_mask: torch.Tensor, flat_bg_mask: torch.Tensor) -> dict:
    diff = pred_hwc - target_hwc
    all_mse = float((diff * diff).mean().item())
    all_psnr = -10.0 * math.log10(max(all_mse, 1e-12))

    def _masked_psnr(mask: torch.Tensor) -> float:
        cnt = int(mask.sum().item())
        if cnt < 16:
            return float("nan")
        m = mask.float().unsqueeze(-1)
        mse = float((((diff * diff) * m).sum().item()) / (3.0 * cnt))
        return -10.0 * math.log10(max(mse, 1e-12))

    return {
        "all_psnr": all_psnr,
        "subj_psnr": _masked_psnr(subj_mask),
        "flat_bg_psnr": _masked_psnr(flat_bg_mask),
        "ssim": compute_ssim(pred_hwc, target_hwc),
        "edge_l1": compute_sobel_edge_l1(pred_hwc, target_hwc),
    }


def _exact_refs() -> list[PluginSpec]:
    return [
        PluginSpec("soft_joint", {"steps": 180, "eval_every": 90}),
        PluginSpec("dead_line_reseed", {"prune_ratio": 0.10, "score_mode": "exact_mse"}),
        PluginSpec(
            "soft_joint",
            {"steps": 120, "eval_every": 60, "tau_start_ratio": 0.09, "tau_end_ratio": 0.035, "lr_geom": 0.001, "lr_rgb": 0.025},
        ),
        PluginSpec("hard_color", {"steps": 150, "eval_every": 50}),
    ]


def build_ablation_recipes() -> list[Recipe]:
    losses = [
        PluginSpec("charb_mse", {"weight": 1.0}),
        PluginSpec("sobel_edge", {"weight": 0.25}),
    ]
    base_refs = [
        PluginSpec("soft_joint", {"steps": 180, "eval_every": 90}),
        PluginSpec("dead_line_reseed", {"prune_ratio": 0.10}),
        PluginSpec("soft_joint", {"steps": 120, "eval_every": 60, "lr_geom": 0.001, "lr_rgb": 0.025}),
        PluginSpec("hard_color", {"steps": 150, "eval_every": 50}),
    ]
    exact_refs = _exact_refs()

    return [
        Recipe(
            name="P6_0_base",
            width=1.6,
            alpha=0.04,
            num_lines=20000,
            background=PluginSpec("fixed"),
            weight_map=PluginSpec("dinov3_focus"),
            initializer=PluginSpec("radon_batch_nms", {"log_every": 10000}),
            losses=losses,
            refiners=base_refs,
        ),
        Recipe(
            name="P6_1_radon_fine",
            width=1.6,
            alpha=0.04,
            num_lines=20000,
            background=PluginSpec("fixed"),
            weight_map=PluginSpec("dinov3_focus"),
            initializer=PluginSpec("radon_fine", {"log_every": 10000}),
            losses=losses,
            refiners=base_refs,
        ),
        Recipe(
            name="P6_2_clean_bg",
            width=1.6,
            alpha=0.04,
            num_lines=20000,
            background=PluginSpec("fixed"),
            weight_map=PluginSpec("dinov3_clean_bg"),
            initializer=PluginSpec("radon_batch_nms", {"log_every": 10000}),
            losses=losses,
            refiners=base_refs,
        ),
        Recipe(
            name="P6_3_exact_reseed",
            width=1.6,
            alpha=0.04,
            num_lines=20000,
            background=PluginSpec("fixed"),
            weight_map=PluginSpec("dinov3_focus"),
            initializer=PluginSpec("radon_batch_nms", {"log_every": 10000}),
            losses=losses,
            refiners=exact_refs,
        ),
        Recipe(
            name="P6_4_clean_exact",
            width=1.6,
            alpha=0.04,
            num_lines=20000,
            background=PluginSpec("fixed"),
            weight_map=PluginSpec("dinov3_clean_bg"),
            initializer=PluginSpec("radon_batch_nms", {"log_every": 10000}),
            losses=losses,
            refiners=exact_refs,
        ),
    ]


def run_ablations():
    image_specs = [
        ("流萤", "example/流萤.jpg"),
        ("芙宁娜", "example/芙宁娜.jpg"),
        ("少偶2", "example/少偶2.jpg"),
    ]
    summary_rows = []

    with weight_map_model_cache(enabled=True):
        for label, img_path in image_specs:
            target = load_image_long_edge(img_path, long_edge=512, device="cuda")
            H, W, _ = target.shape
            subj_mask, flat_bg_mask = build_eval_masks(target)
            print(
                f"\n==================== Deterministic Phase 6 Ablation: {label} ({W}x{H}, "
                f"SubjPx={int(subj_mask.sum())}, FlatBgPx={int(flat_bg_mask.sum())}) ===================="
            )

            recipes = build_ablation_recipes()
            panels = [(f"Target ({W}x{H})\nOrig Reference", target)]
            img_rows = []
            for rec in recipes:
                print(f"\n--- Running {rec.name} on {label} ---")
                res = run_recipe(target, rec, verify_init_canvas=True)
                ev = eval_fixed_masks(res["final_img"], target, subj_mask, flat_bg_mask)
                tot_s = res["stage_times"]["total"]
                init_s = res["stage_times"]["initializer"]
                ref_s = res["stage_times"]["refiners_total"]
                row = {
                    "image": label,
                    "recipe": rec.name,
                    **ev,
                    "init_s": init_s,
                    "ref_s": ref_s,
                    "total_s": tot_s,
                }
                img_rows.append(row)
                summary_rows.append(row)
                fb_str = f"{ev['flat_bg_psnr']:.2f}" if not math.isnan(ev["flat_bg_psnr"]) else "N/A"
                panels.append(
                    (
                        f"{rec.name} ({tot_s:.1f}s)\n"
                        f"All {ev['all_psnr']:.2f} | Subj {ev['subj_psnr']:.2f} | Bg {fb_str}",
                        res["final_img"],
                    )
                )

            grid_path = f"outputs/phase6/phase6_{label}.png"
            make_comparison_grid(grid_path, panels, cols=3)
            print(f"Saved comparison grid: {grid_path}")

            header = (
                f"{'Recipe':<20} | {'AllPSNR':>7} | {'SubjPSNR':>8} | {'FlatBg':>7} | "
                f"{'SSIM':>6} | {'EdgeL1':>6} | {'Init(s)':>7} | {'Ref(s)':>6} | {'Tot(s)':>6}"
            )
            print(f"\n=== {label} Summary ===")
            print(header)
            print("-" * len(header))
            for r in img_rows:
                fb = f"{r['flat_bg_psnr']:7.2f}" if not math.isnan(r["flat_bg_psnr"]) else "    N/A"
                print(
                    f"{r['recipe']:<20} | {r['all_psnr']:7.2f} | {r['subj_psnr']:8.2f} | {fb} | "
                    f"{r['ssim']:6.4f} | {r['edge_l1']:6.4f} | {r['init_s']:7.2f} | {r['ref_s']:6.2f} | {r['total_s']:6.2f}"
                )

        # Part 3: Adaptive Background Module Showcase (fixed white vs adaptive) on 芙芙 (dark) & 少偶2
        print("\n==================== Adaptive Background Showcase (fixed vs adaptive) ====================")
        losses = [
            PluginSpec("charb_mse", {"weight": 1.0}),
            PluginSpec("sobel_edge", {"weight": 0.25}),
        ]
        bg_panels = []
        bg_rows = []
        for label, img_path in [("芙芙", "example/芙芙.jpg"), ("少偶2", "example/少偶2.jpg")]:
            target = load_image_long_edge(img_path, long_edge=512, device="cuda")
            subj_m, flat_m = build_eval_masks(target)
            bg_panels.append((f"Target {label}\nmean={float(target.mean()):.3f}", target))

            for mode_tag, bg_spec in [("fixed_white", PluginSpec("fixed")), ("adaptive_bg", PluginSpec("adaptive"))]:
                # Mode A: Locked N=20000
                rec_n = Recipe(
                    name=f"{label}_{mode_tag}_N20k",
                    width=1.6,
                    alpha=0.04,
                    num_lines=20000,
                    background=bg_spec,
                    weight_map=PluginSpec("dinov3_focus"),
                    initializer=PluginSpec("radon_batch_nms", {"log_every": 10000}),
                    losses=losses,
                    refiners=_exact_refs(),
                )
                res_n = run_recipe(target, rec_n, verify_init_canvas=True)
                ev_n = eval_fixed_masks(res_n["final_img"], target, subj_m, flat_m)
                bg_str = ",".join(f"{c:.2f}" for c in res_n["bg_rgb"])
                bg_panels.append(
                    (
                        f"{mode_tag} N=20k ({res_n['stage_times']['total']:.1f}s)\n"
                        f"All {ev_n['all_psnr']:.2f} | Subj {ev_n['subj_psnr']:.2f} | bg=({bg_str})",
                        res_n["final_img"],
                    )
                )
                bg_rows.append((f"{label} N=20k | {mode_tag}", res_n["num_lines"], res_n["bg_rgb"], ev_n, res_n["stage_times"]["total"]))

                # Mode B: Full-auto (optical_auto + auto stopper)
                rec_a = Recipe(
                    name=f"{label}_{mode_tag}_auto",
                    width=None,
                    alpha=None,
                    num_lines=None,
                    background=bg_spec,
                    weight_map=PluginSpec("dinov3_focus"),
                    config_resolver=PluginSpec("optical_auto"),
                    initializer=PluginSpec("radon_batch_nms", {"log_every": 10000}),
                    stopper=PluginSpec("auto"),
                    losses=losses,
                    refiners=_exact_refs(),
                )
                res_a = run_recipe(target, rec_a, verify_init_canvas=True)
                ev_a = eval_fixed_masks(res_a["final_img"], target, subj_m, flat_m)
                bg_str_a = ",".join(f"{c:.2f}" for c in res_a["bg_rgb"])
                bg_panels.append(
                    (
                        f"{mode_tag} auto N={res_a['num_lines']} ({res_a['stage_times']['total']:.1f}s)\n"
                        f"All {ev_a['all_psnr']:.2f} | Subj {ev_a['subj_psnr']:.2f} | bg=({bg_str_a})",
                        res_a["final_img"],
                    )
                )
                bg_rows.append((f"{label} auto  | {mode_tag}", res_a["num_lines"], res_a["bg_rgb"], ev_a, res_a["stage_times"]["total"]))

        make_comparison_grid("outputs/phase6/phase6_adaptive_bg.png", bg_panels, cols=5)
        print("Saved adaptive background grid: outputs/phase6/phase6_adaptive_bg.png")
        for tag, n_out, bg_out, ev, dt in bg_rows:
            print(
                f"  {tag:<28} | N={n_out:5d} | bg=({bg_out[0]:.2f},{bg_out[1]:.2f},{bg_out[2]:.2f}) | "
                f"All={ev['all_psnr']:.2f} | Subj={ev['subj_psnr']:.2f} | SSIM={ev['ssim']:.4f} | EdgeL1={ev['edge_l1']:.4f} | {dt:.2f}s"
            )

    print("\n=== Deterministic Cross-Image Mean Metrics (流萤, 芙宁娜, 少偶2) ===")
    recipe_names = [r.name for r in build_ablation_recipes()]
    base_rows = [r for r in summary_rows if r["recipe"] == "P6_0_base"]
    base_all = sum(r["all_psnr"] for r in base_rows) / len(base_rows)
    base_subj = sum(r["subj_psnr"] for r in base_rows) / len(base_rows)
    base_ssim = sum(r["ssim"] for r in base_rows) / len(base_rows)
    for rname in recipe_names:
        rows = [r for r in summary_rows if r["recipe"] == rname]
        m_all = sum(r["all_psnr"] for r in rows) / len(rows)
        m_subj = sum(r["subj_psnr"] for r in rows) / len(rows)
        m_ssim = sum(r["ssim"] for r in rows) / len(rows)
        m_edge = sum(r["edge_l1"] for r in rows) / len(rows)
        m_tot = sum(r["total_s"] for r in rows) / len(rows)
        fb_vals = [r["flat_bg_psnr"] for r in rows if not math.isnan(r["flat_bg_psnr"])]
        fb_str = f"{sum(fb_vals)/len(fb_vals):7.2f}" if fb_vals else "    N/A"
        print(
            f"  {rname:<20} | All={m_all:5.2f} ({m_all-base_all:+.2f}) | "
            f"Subj={m_subj:5.2f} ({m_subj-base_subj:+.2f}) | FlatBg={fb_str} | "
            f"SSIM={m_ssim:.4f} ({m_ssim-base_ssim:+.4f}) | EdgeL1={m_edge:.4f} | Time={m_tot:5.2f}s"
        )


if __name__ == "__main__":
    run_unit_tests()
    run_ablations()
