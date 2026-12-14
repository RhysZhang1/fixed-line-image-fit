import os
import sys

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import math
import time
import torch
import torch.nn.functional as F

import engine.plugins  # noqa: F401
from engine import PluginSpec, Recipe, run_recipe
from engine.registry import get_weight_map
from export import compute_sobel_edge_l1, compute_ssim, load_image_long_edge, make_comparison_grid


def _jet_colormap(v01: torch.Tensor) -> torch.Tensor:
    """Map [0, 1] (H, W) tensor to RGB (H, W, 3) jet heatmap."""
    x = torch.clamp(v01, 0.0, 1.0)
    r = torch.clamp(1.5 - torch.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = torch.clamp(1.5 - torch.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = torch.clamp(1.5 - torch.abs(4.0 * x - 1.0), 0.0, 1.0)
    return torch.stack([r, g, b], dim=-1)


def _overlay_heatmap(target_hwc: torch.Tensor, wmap: torch.Tensor) -> torch.Tensor:
    lo = float(wmap.min().item())
    hi = float(wmap.max().item())
    norm = (wmap - lo) / max(hi - lo, 1e-6)
    jet = _jet_colormap(norm)
    return torch.clamp(0.55 * target_hwc + 0.45 * jet, 0.0, 1.0)


@torch.no_grad()
def compute_shared_subject_metrics(
    pred_hwc: torch.Tensor,
    target_hwc: torch.Tensor,
    subj_mask_hw: torch.Tensor,
) -> dict:
    """Evaluate PSNR, L1, and Sobel EdgeL1 strictly inside a shared binary subject mask."""
    m = subj_mask_hw.float().unsqueeze(-1)  # (H, W, 1)
    denom = m.sum().clamp_min(1.0)
    diff = pred_hwc - target_hwc
    mse = float(((diff * diff) * m).sum().item() / (3.0 * denom.item()))
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    l1 = float((diff.abs() * m).sum().item() / (3.0 * denom.item()))

    p = pred_hwc.permute(2, 0, 1).unsqueeze(0)
    t = target_hwc.permute(2, 0, 1).unsqueeze(0)
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=p.device,
        dtype=p.dtype,
    ).view(1, 1, 3, 3).expand(3, 1, 3, 3) / 4.0
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=p.device,
        dtype=p.dtype,
    ).view(1, 1, 3, 3).expand(3, 1, 3, 3) / 4.0
    pgx, pgy = F.conv2d(p, kx, padding=1, groups=3), F.conv2d(p, ky, padding=1, groups=3)
    tgx, tgy = F.conv2d(t, kx, padding=1, groups=3), F.conv2d(t, ky, padding=1, groups=3)
    m_nchw = m.permute(2, 0, 1).unsqueeze(0)
    edge_l1 = float((((pgx - tgx).abs() + (pgy - tgy).abs()) * m_nchw).sum().item() / (3.0 * denom.item()))
    return {"subj_psnr": psnr, "subj_l1": l1, "subj_edge_l1": edge_l1}


def make_p2_champion_recipe(name: str, wm_name: str, extra_losses: list[PluginSpec] | None = None) -> Recipe:
    losses = [
        PluginSpec("charb_mse", {"weight": 1.0}),
        PluginSpec("sobel_edge", {"weight": 0.25}),
    ]
    if extra_losses:
        losses.extend(extra_losses)
    return Recipe(
        name=name,
        width=1.6,
        alpha=0.04,
        num_lines=20000,
        weight_map=PluginSpec(wm_name),
        initializer=PluginSpec("radon_batch_nms", {"log_every": 10000}),
        losses=losses,
        refiners=[
            PluginSpec("soft_joint", {"steps": 180, "eval_every": 90}),
            PluginSpec("dead_line_reseed", {"prune_ratio": 0.10}),
            PluginSpec("soft_joint", {"steps": 120, "eval_every": 60, "lr_geom": 0.001, "lr_rgb": 0.025}),
            PluginSpec("hard_color", {"steps": 150, "eval_every": 50}),
        ],
    )


def run_stage_a_heatmaps(image_specs: list[tuple[str, str]]):
    print("==================== Stage A: Weight Map Heatmaps ====================")
    wm_names = ["focus_cv", "dinov3_focus", "radio_focus", "dino_b8_focus"]
    targets = {}
    ref_masks = {}

    # Resize all panels to uniform visual size in heatmap grid? Wait: aspect ratios differ (vertical vs 胡桃 horizontal),
    # so letterbox to 350x512 or keep separate row grids? No, make_comparison_grid resizes to panel[0] if needed;
    # better: pad each row's images into a 512x512 square tile for clean mixed-aspect display in phase3_heatmaps.png!
    def _pad_square(img_hwc: torch.Tensor, size: int = 512) -> torch.Tensor:
        H, W, _ = img_hwc.shape
        if H == size and W == size:
            return img_hwc
        canvas = torch.full((size, size, 3), 0.14, device=img_hwc.device, dtype=torch.float32)
        y0 = (size - H) // 2
        x0 = (size - W) // 2
        canvas[y0 : y0 + H, x0 : x0 + W] = img_hwc
        return canvas

    panels = []
    for label, path in image_specs:
        tgt = load_image_long_edge(path, long_edge=512, device="cuda")
        targets[label] = tgt
        H, W, _ = tgt.shape
        panels.append((f"{label} ({W}x{H})\nOrig Target", _pad_square(tgt)))
        for wn in wm_names:
            fn = get_weight_map(wn)
            t0 = time.perf_counter()
            wm = fn(tgt)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            print(
                f"  [{label} | {wn:<13}] {dt*1000:6.1f} ms | "
                f"min={wm.min().item():.2f}, mean={wm.mean().item():.2f}, max={wm.max().item():.2f}"
            )
            if wn == "dinov3_focus":
                med = torch.median(wm)
                ref_masks[label] = (wm > med).contiguous()
            ov = _overlay_heatmap(tgt, wm)
            panels.append((f"{label}: {wn}\n{dt*1000:.0f}ms | max={wm.max().item():.2f}", _pad_square(ov)))

    make_comparison_grid("outputs/phase3_heatmaps.png", panels, cols=5)
    return targets, ref_masks


def run_stage_b_ablation(image_specs: list[tuple[str, str]], targets: dict, ref_masks: dict):
    print("\n==================== Stage B: Subject Focus Ablation ====================")
    wm_recipes = [
        ("W0_uniform", "uniform"),
        ("W1_focus_cv", "focus_cv"),
        ("W2_dinov3", "dinov3_focus"),
        ("W3_radio", "radio_focus"),
        ("W4_dino_b8", "dino_b8_focus"),
    ]
    best_wm_for_firefly = ("dinov3_focus", -1e9)

    for label, path in image_specs:
        tgt = targets[label]
        H, W, _ = tgt.shape
        ref_mask = ref_masks[label]
        panels = [(f"Target ({W}x{H})\nOrig Reference", tgt)]
        rows = []

        for rname, wn in wm_recipes:
            print(f"\n=== Running {rname} ({wn}) on {label} ({W}x{H}) ===")
            rec = make_p2_champion_recipe(rname, wn)
            res = run_recipe(tgt, rec, verify_init_canvas=True)
            fm = res["final_metrics"]
            sm = compute_shared_subject_metrics(res["final_img"], tgt, ref_mask)
            st = res["stage_times"]
            rows.append((rname, fm, sm, st))
            panels.append(
                (
                    f"{rname} ({st['total']:.1f}s)\nSubjPSNR {sm['subj_psnr']:.2f} | All {fm['psnr']:.2f}",
                    res["final_img"],
                )
            )
            if label == "流萤" and wn != "uniform":
                # Track best non-uniform weight map by shared subject PSNR
                if sm["subj_psnr"] > best_wm_for_firefly[1]:
                    best_wm_for_firefly = (wn, sm["subj_psnr"])

        make_comparison_grid(f"outputs/phase3_{label}.png", panels, cols=3)
        print(f"\n=== Phase 3 Summary: {label} ({W}x{H}) ===")
        hdr = (
            f"{'Recipe':<14} | {'AllPSNR':>7} | {'AllSSIM':>7} | {'AllEdge':>7} | "
            f"{'SubjPSNR':>8} | {'SubjL1':>7} | {'SubjEdge':>8} | {'WM(s)':>5} | {'Tot(s)':>6}"
        )
        print(hdr)
        print("-" * len(hdr))
        for rname, fm, sm, st in rows:
            print(
                f"{rname:<14} | {fm['psnr']:7.2f} | {fm['ssim']:7.4f} | {fm['edge_l1']:7.4f} | "
                f"{sm['subj_psnr']:8.2f} | {sm['subj_l1']:7.4f} | {sm['subj_edge_l1']:8.4f} | "
                f"{st['weight_map']:5.2f} | {st['total']:6.2f}"
            )

    return best_wm_for_firefly[0]


def run_stage_c_dinov2_loss(tgt: torch.Tensor, ref_mask: torch.Tensor, best_wm: str):
    print(f"\n==================== Stage C: DINOv2 Perceptual Loss on 流萤 (wm={best_wm}) ====================")
    rec_base = make_p2_champion_recipe("No_DINOv2_Loss", best_wm)
    rec_perc = make_p2_champion_recipe(
        "With_DINOv2_Loss",
        best_wm,
        extra_losses=[PluginSpec("dinov2_perceptual", {"weight": 0.08})],
    )
    res_base = run_recipe(tgt, rec_base, verify_init_canvas=True)
    res_perc = run_recipe(tgt, rec_perc, verify_init_canvas=True)

    sm_b = compute_shared_subject_metrics(res_base["final_img"], tgt, ref_mask)
    sm_p = compute_shared_subject_metrics(res_perc["final_img"], tgt, ref_mask)
    H, W, _ = tgt.shape
    panels = [
        (f"Target ({W}x{H})\nOrig Reference", tgt),
        (
            f"Without DINOv2 ({res_base['stage_times']['total']:.1f}s)\n"
            f"SubjPSNR {sm_b['subj_psnr']:.2f} | SSIM {res_base['final_metrics']['ssim']:.3f}",
            res_base["final_img"],
        ),
        (
            f"+DINOv2 Loss ({res_perc['stage_times']['total']:.1f}s)\n"
            f"SubjPSNR {sm_p['subj_psnr']:.2f} | SSIM {res_perc['final_metrics']['ssim']:.3f}",
            res_perc["final_img"],
        ),
    ]
    make_comparison_grid("outputs/phase3_dinov2_loss_流萤.png", panels, cols=3)

    print("\n=== Stage C Summary: DINOv2 Perceptual Loss (流萤) ===")
    for tag, r, sm in [("Without DINOv2", res_base, sm_b), ("+DINOv2 Loss", res_perc, sm_p)]:
        fm = r["final_metrics"]
        print(
            f"  {tag:<16} | AllPSNR={fm['psnr']:.2f} | SSIM={fm['ssim']:.4f} | "
            f"SubjPSNR={sm['subj_psnr']:.2f} | SubjEdge={sm['subj_edge_l1']:.4f} | Tot={r['stage_times']['total']:.2f}s"
        )


def main():
    os.makedirs("outputs", exist_ok=True)
    image_specs = [
        ("流萤", "example/流萤.jpg"),
        ("芙宁娜", "example/芙宁娜.jpg"),
        ("胡桃", "example/胡桃.png"),
    ]
    targets, ref_masks = run_stage_a_heatmaps(image_specs)
    best_wm = run_stage_b_ablation(image_specs, targets, ref_masks)
    run_stage_c_dinov2_loss(targets["流萤"], ref_masks["流萤"], best_wm)


if __name__ == "__main__":
    main()
