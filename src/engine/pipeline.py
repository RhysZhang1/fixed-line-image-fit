import time
import torch

import engine.plugins  # noqa: F401 - register built-in plugins
from export import evaluate_metrics_with_weight, save_run_outputs
from renderer import hard_render_lines
from engine.registry import (
    get_background,
    get_config_resolver,
    get_initializer,
    get_refiner,
    get_weight_map,
)
from engine.plugins.losses import build_composite_loss
from engine.types import PipelineContext, Recipe


def run_recipe(
    target: torch.Tensor,
    recipe: Recipe,
    init_canvas: torch.Tensor | None = None,
    verify_init_canvas: bool = False,
    out_dir: str | None = None,
    auto_number: bool = False,
) -> dict:
    """Execute a 6-slot plugin Recipe on target (H, W, 3) CUDA float32 tensor."""
    assert target.is_cuda and target.dtype == torch.float32
    H, W, _ = target.shape
    t_total0 = time.perf_counter()
    stage_times: dict[str, float] = {}

    # 1. WeightMap
    t0 = time.perf_counter()
    wm_fn = get_weight_map(recipe.weight_map.name)
    weight_map = wm_fn(target, **recipe.weight_map.params).contiguous()
    torch.cuda.synchronize()
    stage_times["weight_map"] = time.perf_counter() - t0

    # 2. Background (strictly fixed unless explicitly enabled via recipe.background)
    t0 = time.perf_counter()
    if init_canvas is None:
        bg_fn = get_background(recipe.background.name)
        resolved_bg_rgb, bg_meta = bg_fn(target, weight_map, recipe, **recipe.background.params)
        init_canvas = (
            torch.tensor(resolved_bg_rgb, device=target.device, dtype=torch.float32)
            .view(1, 1, 3)
            .expand(H, W, 3)
            .contiguous()
        )
    else:
        resolved_bg_rgb = tuple(float(x) for x in init_canvas[0, 0].detach().cpu().tolist())
        bg_meta = {"mode": "custom_tensor", "optimize_bg": False}
    torch.cuda.synchronize()
    stage_times["background"] = time.perf_counter() - t0

    # 3. ConfigResolver
    t0 = time.perf_counter()
    res_fn = get_config_resolver(recipe.config_resolver.name)
    resolved = res_fn(
        target,
        weight_map,
        recipe,
        bg_rgb_override=resolved_bg_rgb,
        **recipe.config_resolver.params,
    )
    if len(resolved) == 4:
        width, alpha, num_lines, resolver_meta = resolved
    else:
        width, alpha, num_lines = resolved
        resolver_meta = {}
    stage_times["config_resolver"] = time.perf_counter() - t0

    ctx = PipelineContext(
        target=target,
        init_canvas=init_canvas,
        weight_map=weight_map,
        width=width,
        alpha=alpha,
        num_lines=num_lines,
        stage_times=stage_times,
        extra={**resolver_meta, **bg_meta},
    )

    # 3. Initializer (+ Stopper)
    t0 = time.perf_counter()
    init_fn = get_initializer(recipe.initializer.name)
    ctx.lines = init_fn(ctx, stopper_spec=recipe.stopper, **recipe.initializer.params)
    torch.cuda.synchronize()
    stage_times["initializer"] = time.perf_counter() - t0

    if verify_init_canvas and "init_canvas_out" in ctx.extra:
        hard_chk = hard_render_lines(ctx.init_canvas, ctx.lines, width=width, alpha=alpha)
        diff = (ctx.extra["init_canvas_out"] - hard_chk).abs().max().item()
        assert diff < 1e-4, f"Initializer canvas mismatch vs HardLineRenderer: {diff}"

    init_img, init_metrics = evaluate_metrics_with_weight(
        target, ctx.init_canvas, ctx.lines, width=width, alpha=alpha, weight_map=weight_map
    )

    # 4. Losses + Refiners
    loss_fn = build_composite_loss(recipe.losses)
    t0 = time.perf_counter()
    for idx, ref_spec in enumerate(recipe.refiners):
        t_r = time.perf_counter()
        ref_fn = get_refiner(ref_spec.name)
        ctx.lines = ref_fn(ctx, loss_fn, **ref_spec.params)
        torch.cuda.synchronize()
        stage_times[f"refiner_{idx}_{ref_spec.name}"] = time.perf_counter() - t_r
    stage_times["refiners_total"] = time.perf_counter() - t0

    if "_monotone_guard" in ctx.extra:
        guard_loss, guard_lines, guard_canvas = ctx.extra["_monotone_guard"]
        with torch.no_grad():
            chk_img = hard_render_lines(ctx.init_canvas, ctx.lines, width=width, alpha=alpha)
            final_loss = float(loss_fn(chk_img, target, weight_map).item())
        if guard_loss < final_loss:
            print(
                f"  [Pipeline:monotone_guard] Restored pre-reorder checkpoint "
                f"(HardLoss {final_loss:.4f} -> {guard_loss:.4f})"
            )
            ctx.lines = guard_lines
            ctx.init_canvas = guard_canvas

    final_bg_rgb = tuple(float(x) for x in ctx.init_canvas[0, 0].detach().cpu().tolist())
    final_img, final_metrics = evaluate_metrics_with_weight(
        target, ctx.init_canvas, ctx.lines, width=width, alpha=alpha, weight_map=weight_map
    )
    stage_times["total"] = time.perf_counter() - t_total0

    result = {
        "recipe": recipe,
        "width": width,
        "alpha": alpha,
        "num_lines": int(ctx.lines.shape[0]),
        "lines": ctx.lines,
        "bg_rgb": final_bg_rgb,
        "bg_meta": bg_meta,
        "weight_map": weight_map,
        "resolver_meta": resolver_meta,
        "init_img": init_img,
        "init_metrics": init_metrics,
        "final_img": final_img,
        "final_metrics": final_metrics,
        "stage_times": stage_times,
    }
    if out_dir is not None:
        saved_dir = save_run_outputs(out_dir, result, target_hwc=target, auto_number=auto_number)
        result["out_dir"] = saved_dir
    return result
