import gc
import os
import sys
import time

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import renderer
from engine.pipeline import run_recipe
from engine.registry import get_weight_map
from engine.types import PluginSpec, Recipe
from export import (
    export_hires_from_lines,
    load_image_long_edge,
    make_comparison_grid,
)


def run_unit_tests():
    print("=== Phase 5 Unit Tests ===")
    torch.manual_seed(0)
    H, W = 512, 350
    N = 4000
    bg = (1.0, 1.0, 1.0)
    lines = torch.empty((N, 5), device="cuda", dtype=torch.float32)
    lines[:, 0] = (torch.rand(N, device="cuda") * 2.0 - 1.0) * 300.0
    lines[:, 1] = torch.rand(N, device="cuda") * np.pi
    lines[:, 2:5] = torch.rand((N, 3), device="cuda")

    init_full = torch.ones((H, W, 3), device="cuda", dtype=torch.float32)
    full_img = renderer.hard_render_lines(init_full, lines, width=1.6, alpha=0.05)
    full_u8 = (torch.clamp(full_img, 0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()

    striped_u8 = renderer.hard_render_lines_striped(
        lines, H=H, W=W, width=1.6, alpha=0.05, bg_rgb=bg, strip_h=64
    )
    max_u8_diff = int(np.abs(full_u8.astype(np.int16) - striped_u8.astype(np.int16)).max())
    print(f"  [Test 1] hard_render_lines_striped (strip_h=64) vs full: max_uint8_diff={max_u8_diff}")
    assert max_u8_diff == 0, f"Striped hard render mismatch: {max_u8_diff}"

    Hs, Ws, Ns = 128, 96, 600
    lines_s = torch.empty((Ns, 5), device="cuda", dtype=torch.float32)
    lines_s[:, 0] = (torch.rand(Ns, device="cuda") * 2.0 - 1.0) * 70.0
    lines_s[:, 1] = torch.rand(Ns, device="cuda") * np.pi
    lines_s[:, 2:5] = torch.rand((Ns, 3), device="cuda")

    init1 = torch.ones((Hs, Ws, 3), device="cuda", dtype=torch.float32, requires_grad=True)
    l1 = lines_s.clone().detach().requires_grad_(True)
    out1 = renderer.soft_render_lines(init1, l1, width=1.6, alpha=0.05, tau=0.2)
    g_out = torch.randn_like(out1)
    out1.backward(g_out)
    gi1, gl1 = init1.grad.detach().clone(), l1.grad.detach().clone()

    old_cap = renderer._MAX_CKPT_BYTES
    try:
        renderer._MAX_CKPT_BYTES = 1  # Force striped checkpointed backward
        init2 = torch.ones((Hs, Ws, 3), device="cuda", dtype=torch.float32, requires_grad=True)
        l2 = lines_s.clone().detach().requires_grad_(True)
        out2 = renderer.soft_render_lines(init2, l2, width=1.6, alpha=0.05, tau=0.2)
        out2.backward(g_out)
        gi2, gl2 = init2.grad.detach().clone(), l2.grad.detach().clone()
    finally:
        renderer._MAX_CKPT_BYTES = old_cap

    cos_l = float(F.cosine_similarity(gl1.flatten(), gl2.flatten(), dim=0).item())
    cos_i = float(F.cosine_similarity(gi1.flatten(), gi2.flatten(), dim=0).item())
    diff_l = float((gl1 - gl2).abs().max().item())
    diff_i = float((gi1 - gi2).abs().max().item())
    print(
        f"  [Test 2] SoftLineRenderFn striped backward: "
        f"grad_lines cos={cos_l:.7f} max_diff={diff_l:.3e} | grad_init cos={cos_i:.7f} max_diff={diff_i:.3e}"
    )
    assert cos_l > 0.999999 and cos_i > 0.999999
    assert diff_l < 1e-5 and diff_i < 1e-5

    scaled, dst_lw = renderer.scale_lines_to_resolution(lines, 512, 299, 7087, 4134, 1.6)
    assert torch.isfinite(scaled).all()
    assert bool(((scaled[:, 1] >= 0.0) & (scaled[:, 1] < np.pi + 1e-6)).all())
    print(f"  [Test 3] scale_lines_to_resolution (512x299 -> 7087x4134): dst_line_width={dst_lw:.4f} [PASS]")


def _fit_and_measure_peak(target: torch.Tensor, recipe: Recipe, out_dir: str) -> tuple[dict, float]:
    """Compute weight map first, reset CUDA peak stats, then run fit+refiners to isolate engine peak VRAM."""
    H, W, _ = target.shape
    init_canvas = (
        torch.tensor(recipe.bg_rgb, device=target.device, dtype=torch.float32)
        .view(1, 1, 3)
        .expand(H, W, 3)
        .contiguous()
    )
    wm_fn = get_weight_map(recipe.weight_map.name)
    wmap = wm_fn(target, **recipe.weight_map.params).contiguous()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Pass precomputed weight_map via custom callable wrapper or measure directly with weight_map in run_recipe
    # Here we wrap weight_map temporarily with an explicit constant plugin or measure whole run_recipe cleanly.
    # Let's run run_recipe on the same recipe, and also measure refiner peak explicitly inside:
    del wmap
    res = run_recipe(target, recipe, init_canvas=init_canvas, out_dir=out_dir)
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return res, peak_mb


def run_hutao_8k_benchmark():
    img_path = "example/胡桃.png"
    with Image.open(img_path) as im:
        orig_w, orig_h = im.size
        orig_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    print(f"\n=== Phase 5 8K Benchmark on {img_path} ({orig_w}x{orig_h}) ===")

    losses = [
        PluginSpec("charb_mse", {"weight": 1.0}),
        PluginSpec("sobel_edge", {"weight": 0.25}),
    ]

    # Exp A: 512px fit -> 8K lossless vector export
    print("\n--- Exp A: work_512_to_8k ---")
    t512 = load_image_long_edge(img_path, long_edge=512, device="cuda")
    rec_512 = Recipe(
        name="work_512",
        width=1.6,
        alpha=0.04,
        num_lines=None,
        weight_map=PluginSpec("dinov3_focus"),
        config_resolver=PluginSpec("optical_auto"),
        initializer=PluginSpec("radon_batch_nms"),
        stopper=PluginSpec("auto"),
        losses=losses,
        refiners=[
            PluginSpec("soft_joint", {"steps": 180, "eval_every": 90}),
            PluginSpec("dead_line_reseed", {"prune_ratio": 0.10}),
            PluginSpec("soft_joint", {"steps": 120, "eval_every": 60, "lr_geom": 0.001, "lr_rgb": 0.025}),
            PluginSpec("hard_color", {"steps": 150, "eval_every": 50}),
        ],
    )
    dir_a = "outputs/phase5/胡桃_8k/work_512_to_8k"
    res_a, _ = _fit_and_measure_peak(t512, rec_512, dir_a)
    torch.cuda.reset_peak_memory_stats()
    exp_a = export_hires_from_lines(
        lines=res_a["lines"],
        src_w=t512.shape[1],
        src_h=t512.shape[0],
        src_line_width=res_a["width"],
        alpha=res_a["alpha"],
        bg_rgb=rec_512.bg_rgb,
        dst_w=orig_w,
        dst_h=orig_h,
        out_png_path=os.path.join(dir_a, "result_8k.png"),
        out_json_path=os.path.join(dir_a, "lines_8k.json"),
        strip_h=512,
    )
    peak_8k_a = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    print(
        f"  [Exp A] N={res_a['num_lines']} | fit={res_a['stage_times']['total']:.2f}s | "
        f"8K_render={exp_a['render_seconds']:.2f}s | png_save={exp_a['save_seconds']:.2f}s | "
        f"8K_peak_VRAM={peak_8k_a:.1f} MB | scaled_w={exp_a['dst_line_width']:.2f}px"
    )

    # Bicubic baseline of 512px work result -> 8K
    bicubic_pil = Image.open(os.path.join(dir_a, "result.png")).convert("RGB").resize(
        (orig_w, orig_h), Image.Resampling.BICUBIC
    )
    bicubic_arr = np.asarray(bicubic_pil, dtype=np.uint8)
    del t512
    gc.collect()
    torch.cuda.empty_cache()

    # Exp B: 1536px fit -> 8K lossless vector export (verifying low-VRAM striped backward!)
    print("\n--- Exp B: work_1536_to_8k ---")
    t1536 = load_image_long_edge(img_path, long_edge=1536, device="cuda")
    rec_1536 = Recipe(
        name="work_1536",
        width=2.4,
        alpha=0.04,
        num_lines=None,
        weight_map=PluginSpec("dinov3_focus"),
        config_resolver=PluginSpec("optical_auto"),
        initializer=PluginSpec("radon_batch_nms"),
        stopper=PluginSpec("auto"),
        losses=losses,
        refiners=[
            PluginSpec("soft_joint", {"steps": 120, "eval_every": 60}),
            PluginSpec("dead_line_reseed", {"prune_ratio": 0.10}),
            PluginSpec("soft_joint", {"steps": 80, "eval_every": 40, "lr_geom": 0.001, "lr_rgb": 0.025}),
            PluginSpec("hard_color", {"steps": 100, "eval_every": 50}),
        ],
    )
    dir_b = "outputs/phase5/胡桃_8k/work_1536_to_8k"
    res_b, peak_fit_b = _fit_and_measure_peak(t1536, rec_1536, dir_b)
    torch.cuda.reset_peak_memory_stats()
    exp_b = export_hires_from_lines(
        lines=res_b["lines"],
        src_w=t1536.shape[1],
        src_h=t1536.shape[0],
        src_line_width=res_b["width"],
        alpha=res_b["alpha"],
        bg_rgb=rec_1536.bg_rgb,
        dst_w=orig_w,
        dst_h=orig_h,
        out_png_path=os.path.join(dir_b, "result_8k.png"),
        out_json_path=os.path.join(dir_b, "lines_8k.json"),
        strip_h=512,
    )
    peak_8k_b = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    print(
        f"  [Exp B] N={res_b['num_lines']} | fit={res_b['stage_times']['total']:.2f}s "
        f"(PSNR={res_b['final_metrics']['psnr']:.2f} dB, SSIM={res_b['final_metrics']['ssim']:.4f}, "
        f"peak_VRAM_incl_DINOv3={peak_fit_b:.1f} MB) | "
        f"8K_render={exp_b['render_seconds']:.2f}s | png_save={exp_b['save_seconds']:.2f}s | "
        f"8K_peak_VRAM={peak_8k_b:.1f} MB | scaled_w={exp_b['dst_line_width']:.2f}px"
    )

    # Check 1:1 512x512 native 8K crops
    vec_512_arr = np.asarray(Image.open(os.path.join(dir_a, "result_8k.png")).convert("RGB"), dtype=np.uint8)
    vec_1536_arr = np.asarray(Image.open(os.path.join(dir_b, "result_8k.png")).convert("RGB"), dtype=np.uint8)

    # Crop 1: Face / Eyes (794:1306, 644:1156); Crop 2: Leg red flower tie (2694:3206, 2344:2856)
    def _crop_tensor(arr: np.ndarray, x0: int, y0: int, sz: int = 512) -> torch.Tensor:
        sub = arr[y0 : y0 + sz, x0 : x0 + sz].astype(np.float32) / 255.0
        return torch.from_numpy(sub)

    panels = [
        ("Crop1 Face (Orig 8K)\n7087x4134 [794:1306,644:1156]", _crop_tensor(orig_arr, 794, 644)),
        ("512px Bicubic->8K\nRaster Upscale (Blurry)", _crop_tensor(bicubic_arr, 794, 644)),
        (f"512px Fit->8K Vector\nw={exp_a['dst_line_width']:.1f}px | N={res_a['num_lines']}", _crop_tensor(vec_512_arr, 794, 644)),
        (f"1536px Fit->8K Vector\nw={exp_b['dst_line_width']:.1f}px | N={res_b['num_lines']}", _crop_tensor(vec_1536_arr, 794, 644)),
        ("Crop2 Ribbon (Orig 8K)\n7087x4134 [2694:3206,2344:2856]", _crop_tensor(orig_arr, 2694, 2344)),
        ("512px Bicubic->8K\nRaster Upscale (Blurry)", _crop_tensor(bicubic_arr, 2694, 2344)),
        (f"512px Fit->8K Vector\nw={exp_a['dst_line_width']:.1f}px | N={res_a['num_lines']}", _crop_tensor(vec_512_arr, 2694, 2344)),
        (f"1536px Fit->8K Vector\nw={exp_b['dst_line_width']:.1f}px | N={res_b['num_lines']}", _crop_tensor(vec_1536_arr, 2694, 2344)),
    ]
    make_comparison_grid("outputs/phase5/胡桃_8k/crops_compare.png", panels, cols=4)
    print("Saved 8K 1:1 crop comparison to outputs/phase5/胡桃_8k/crops_compare.png")


if __name__ == "__main__":
    run_unit_tests()
    run_hutao_8k_benchmark()
