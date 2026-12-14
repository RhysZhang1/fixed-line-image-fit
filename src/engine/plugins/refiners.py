import math
import time
import torch

from renderer import (
    compute_line_contributions,
    compute_line_exact_utilities,
    compute_line_priority_stats,
    hard_render_colors,
    hard_render_lines,
    soft_render_lines,
)
from engine.geometry import canonicalize_lines, decode_lines, encode_lines
from engine.registry import get_initializer, register_refiner
from engine.types import PipelineContext


def _init_bg_param(init_canvas: torch.Tensor, extra: dict):
    """Create bounded differentiable background RGB parameter around initial anchor."""
    anchor_list = extra.get("init_bg_rgb")
    anchor_bg = (
        torch.tensor(anchor_list, device=init_canvas.device, dtype=torch.float32)
        if anchor_list is not None
        else init_canvas[0, 0].detach().clone()
    )
    max_drift = float(extra.get("bg_max_drift", 0.06))
    if max_drift > 0.0:
        lo_bg = torch.clamp(anchor_bg - max_drift, 0.0, 1.0)
        hi_bg = torch.clamp(anchor_bg + max_drift, 0.0, 1.0)
    else:
        lo_bg = torch.zeros(3, device=init_canvas.device, dtype=torch.float32)
        hi_bg = torch.ones(3, device=init_canvas.device, dtype=torch.float32)
    span = (hi_bg - lo_bg).clamp_min(1e-5)
    cur_bg = torch.clamp(init_canvas[0, 0], lo_bg, hi_bg)
    frac0 = torch.clamp((cur_bg - lo_bg) / span, 1e-4, 1.0 - 1e-4)
    bg_raw = torch.logit(frac0).detach().requires_grad_(True)

    def _decode_bg() -> torch.Tensor:
        return torch.where((hi_bg - lo_bg) < 1e-5, lo_bg, lo_bg + span * torch.sigmoid(bg_raw))

    return bg_raw, _decode_bg


@register_refiner("none")
def none_refiner(ctx: PipelineContext, loss_fn, **kwargs) -> torch.Tensor:
    return ctx.lines


@register_refiner("soft_joint")
def soft_joint_refiner(
    ctx: PipelineContext,
    loss_fn,
    steps: int = 400,
    tau_start: float | None = None,
    tau_end: float | None = None,
    tau_start_ratio: float = 0.18,
    tau_end_ratio: float = 0.05,
    lr_geom: float = 0.0015,
    lr_rgb: float = 0.03,
    lr_bg: float = 0.005,
    optimize_bg: bool | None = None,
    eval_every: int = 100,
    **kwargs,
) -> torch.Tensor:
    """Global differentiable refinement over (rho, theta, R, G, B) with SoftLineRenderer."""
    target = ctx.target
    init_canvas = ctx.init_canvas
    weight_map = ctx.weight_map
    H, W, _ = target.shape
    width = ctx.width
    alpha = ctx.alpha
    lines_in = ctx.lines
    device = target.device

    if tau_start is None:
        tau_start = float(tau_start_ratio) * width
    if tau_end is None:
        tau_end = float(tau_end_ratio) * width
    opt_bg = bool(ctx.extra.get("optimize_bg", False)) if optimize_bg is None else bool(optimize_bg)

    th0, u0, rgb0 = encode_lines(lines_in.to(device), H, W, width=width)
    theta = th0.clone().detach().requires_grad_(True)
    u_raw = u0.clone().detach().requires_grad_(True)
    rgb_raw = rgb0.clone().detach().requires_grad_(True)

    param_groups = [
        {"params": [theta, u_raw], "lr": lr_geom},
        {"params": [rgb_raw], "lr": lr_rgb},
    ]
    bg_raw, decode_bg = (None, None)
    if opt_bg:
        bg_raw, decode_bg = _init_bg_param(init_canvas, ctx.extra)
        param_groups.append({"params": [bg_raw], "lr": lr_bg})

    opt = torch.optim.Adam(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    best_hard_loss = float("inf")
    best_lines = None
    best_bg = init_canvas[0, 0].detach().clone()

    def _cur_canvas():
        if decode_bg is None:
            return init_canvas
        return decode_bg().view(1, 1, 3).expand(H, W, 3).contiguous()

    def _eval_and_record():
        nonlocal best_hard_loss, best_lines, best_bg
        with torch.no_grad():
            cur = canonicalize_lines(decode_lines(theta, u_raw, rgb_raw, H, W, width=width))
            c_in = _cur_canvas()
            hard_img = hard_render_lines(c_in, cur, width=width, alpha=alpha)
            mse = ((hard_img - target) ** 2).mean().item()
            psnr = -10.0 * math.log10(max(mse, 1e-12))
            hloss = float(loss_fn(hard_img, target, weight_map).item())
            if hloss < best_hard_loss:
                best_hard_loss = hloss
                best_lines = cur.detach().clone()
                if decode_bg is not None:
                    best_bg = decode_bg().detach().clone()
            return psnr, hloss

    init_psnr, init_hloss = _eval_and_record()
    print(f"  [Refiner:soft_joint] init HardLoss={init_hloss:.4f} | Hard PSNR={init_psnr:.2f} dB")

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        frac = (step - 1) / max(steps - 1, 1)
        tau = tau_start * ((tau_end / tau_start) ** frac)

        opt.zero_grad(set_to_none=True)
        cur_lines = decode_lines(theta, u_raw, rgb_raw, H, W, width=width)
        pred = soft_render_lines(_cur_canvas(), cur_lines, width=width, alpha=alpha, tau=tau)
        loss = loss_fn(pred, target, weight_map)
        loss.backward()
        clip_params = [theta, u_raw, rgb_raw] + ([bg_raw] if bg_raw is not None else [])
        torch.nn.utils.clip_grad_norm_(clip_params, max_norm=5.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == steps:
            hard_psnr, hard_loss = _eval_and_record()
            dt = time.perf_counter() - t0
            print(
                f"  [Refiner:soft_joint] step {step:3d}/{steps} | tau={tau:.3f} | "
                f"SoftLoss={loss.item():.4f} | HardLoss={hard_loss:.4f} (best={best_hard_loss:.4f}) | "
                f"Hard PSNR={hard_psnr:.2f} dB | {dt:.1f}s"
            )

    torch.cuda.synchronize()
    if bg_raw is not None:
        ctx.init_canvas = best_bg.view(1, 1, 3).expand(H, W, 3).contiguous()
    return best_lines


@register_refiner("hard_color")
def hard_color_refiner(
    ctx: PipelineContext,
    loss_fn,
    steps: int = 150,
    lr: float = 0.08,
    lr_bg: float = 0.005,
    optimize_bg: bool | None = None,
    eval_every: int = 50,
    **kwargs,
) -> torch.Tensor:
    """Exact strict hard-cutoff global color optimization (fixed geometry, zero checkpoints)."""
    target = ctx.target
    init_canvas = ctx.init_canvas
    weight_map = ctx.weight_map
    H, W, _ = target.shape
    width = ctx.width
    alpha = ctx.alpha
    lines_in = canonicalize_lines(ctx.lines.to(target.device))
    opt_bg = bool(ctx.extra.get("optimize_bg", False)) if optimize_bg is None else bool(optimize_bg)

    geom = lines_in[:, :2].detach().contiguous()
    rgb_init = torch.clamp(lines_in[:, 2:5], 1e-4, 1.0 - 1e-4)
    rgb_raw = torch.logit(rgb_init).detach().requires_grad_(True)

    param_groups = [{"params": [rgb_raw], "lr": lr}]
    bg_raw, decode_bg = (None, None)
    if opt_bg:
        bg_raw, decode_bg = _init_bg_param(init_canvas, ctx.extra)
        param_groups.append({"params": [bg_raw], "lr": lr_bg})

    opt = torch.optim.Adam(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.005)

    best_loss = float("inf")
    best_rgb = lines_in[:, 2:5].detach().clone()
    best_bg = init_canvas[0, 0].detach().clone()

    def _cur_canvas():
        if decode_bg is None:
            return init_canvas
        return decode_bg().view(1, 1, 3).expand(H, W, 3).contiguous()

    def _eval_and_record():
        nonlocal best_loss, best_rgb, best_bg
        with torch.no_grad():
            rgb_cur = torch.sigmoid(rgb_raw)
            hard_img = hard_render_colors(_cur_canvas(), geom, rgb_cur, width=width, alpha=alpha)
            mse = ((hard_img - target) ** 2).mean().item()
            psnr = -10.0 * math.log10(max(mse, 1e-12))
            hloss = float(loss_fn(hard_img, target, weight_map).item())
            if hloss < best_loss:
                best_loss = hloss
                best_rgb = rgb_cur.detach().clone()
                if decode_bg is not None:
                    best_bg = decode_bg().detach().clone()
            return psnr, hloss

    init_psnr, init_hloss = _eval_and_record()
    print(f"  [Refiner:hard_color] init HardLoss={init_hloss:.4f} | Hard PSNR={init_psnr:.2f} dB")

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        rgb_cur = torch.sigmoid(rgb_raw)
        pred = hard_render_colors(_cur_canvas(), geom, rgb_cur, width=width, alpha=alpha)
        loss = loss_fn(pred, target, weight_map)
        loss.backward()
        clip_params = [rgb_raw] + ([bg_raw] if bg_raw is not None else [])
        torch.nn.utils.clip_grad_norm_(clip_params, max_norm=5.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == steps:
            hard_psnr, hard_loss = _eval_and_record()
            dt = time.perf_counter() - t0
            print(
                f"  [Refiner:hard_color] step {step:3d}/{steps} | "
                f"HardLoss={hard_loss:.4f} (best={best_loss:.4f}) | "
                f"Hard PSNR={hard_psnr:.2f} dB | {dt:.2f}s"
            )

    torch.cuda.synchronize()
    if bg_raw is not None:
        ctx.init_canvas = best_bg.view(1, 1, 3).expand(H, W, 3).contiguous()
    return torch.cat([geom, best_rgb], dim=1)


@register_refiner("dead_line_reseed")
@torch.no_grad()
def dead_line_reseed_refiner(
    ctx: PipelineContext,
    loss_fn,
    prune_ratio: float = 0.10,
    batch_schedule: tuple[int, int, int] = (4, 8, 16),
    score_mode: str = "transmittance_l1",
    initializer: str = "radon_batch_nms",
    initializer_params: dict | None = None,
    seed: int = 123,
    **kwargs,
) -> torch.Tensor:
    """Prune lowest-utility lines and re-seed fresh lines on the surviving residual."""
    target = ctx.target
    init_canvas = ctx.init_canvas
    weight_map = ctx.weight_map
    width = ctx.width
    alpha = ctx.alpha
    lines_in = canonicalize_lines(ctx.lines.to(target.device))
    N = lines_in.shape[0]
    k_prune = max(1, min(N - 1, int(round(prune_ratio * N))))

    t0 = time.perf_counter()
    before_img = hard_render_lines(init_canvas, lines_in, width=width, alpha=alpha)
    before_psnr = -10.0 * math.log10(max(((before_img - target) ** 2).mean().item(), 1e-12))
    before_loss = float(loss_fn(before_img, target, weight_map).item())

    if score_mode == "exact_mse":
        wn_2d = weight_map / torch.clamp(weight_map.mean(), min=1e-6)
        scores = compute_line_exact_utilities(
            init_canvas, target, lines_in, wn_2d, width=width, alpha=alpha
        )
    elif score_mode == "transmittance_l1":
        scores = compute_line_contributions(init_canvas, lines_in, weight_map, width=width, alpha=alpha)
    else:
        raise ValueError(f"Unknown dead_line_reseed score_mode: {score_mode!r}")

    _, prune_idx = torch.topk(-scores, k=k_prune)
    keep_mask = torch.ones(N, device=lines_in.device, dtype=torch.bool)
    keep_mask[prune_idx] = False
    surviving = lines_in[keep_mask].contiguous()

    surv_canvas = hard_render_lines(init_canvas, surviving, width=width, alpha=alpha)
    sub_ctx = PipelineContext(
        target=target,
        init_canvas=surv_canvas,
        weight_map=weight_map,
        width=width,
        alpha=alpha,
        num_lines=k_prune,
    )
    init_fn = get_initializer(initializer)
    init_kw = dict(initializer_params) if initializer_params else {}
    fresh = init_fn(sub_ctx, batch_schedule=batch_schedule, seed=seed, log_every=0, **init_kw)
    out_lines = torch.cat([surviving, fresh], dim=0).contiguous()

    after_img = hard_render_lines(init_canvas, out_lines, width=width, alpha=alpha)
    after_psnr = -10.0 * math.log10(max(((after_img - target) ** 2).mean().item(), 1e-12))
    after_loss = float(loss_fn(after_img, target, weight_map).item())
    dt = time.perf_counter() - t0
    print(
        f"  [Refiner:dead_line_reseed:{score_mode}] pruned {k_prune}/{N} ({100*prune_ratio:.0f}%) | "
        f"HardLoss {before_loss:.4f} -> {after_loss:.4f} | "
        f"Hard PSNR {before_psnr:.2f} -> {after_psnr:.2f} dB | {dt:.2f}s"
    )
    return out_lines


def _robust_norm01_1d(x: torch.Tensor, q_lo: float = 0.05, q_hi: float = 0.95) -> torch.Tensor:
    lo = torch.quantile(x, q_lo)
    hi = torch.quantile(x, q_hi)
    if float((hi - lo).item()) < 1e-6:
        return torch.zeros_like(x)
    return torch.clamp((x - lo) / (hi - lo), 0.0, 1.0)


@register_refiner("layer_reorder")
def layer_reorder_refiner(
    ctx: PipelineContext,
    loss_fn,
    strength: float = 0.30,
    err_penalty: float = 1.25,
    adapt_steps: int = 50,
    adapt_lr: float = 0.06,
    **kwargs,
) -> torch.Tensor:
    """Reorder Z-order so high-focus accurate strokes sit near top while mismatched lines move earlier."""
    target = ctx.target
    init_canvas = ctx.init_canvas
    weight_map = ctx.weight_map
    width = ctx.width
    alpha = ctx.alpha
    lines_in = canonicalize_lines(ctx.lines.to(target.device))
    N = lines_in.shape[0]
    if N <= 1:
        return lines_in

    t0 = time.perf_counter()
    with torch.no_grad():
        before_img = hard_render_lines(init_canvas, lines_in, width=width, alpha=alpha)
        before_loss = float(loss_fn(before_img, target, weight_map).item())
        before_psnr = -10.0 * math.log10(max(((before_img - target) ** 2).mean().item(), 1e-12))

        prev_guard = ctx.extra.get("_monotone_guard")
        if prev_guard is None or before_loss < prev_guard[0]:
            ctx.extra["_monotone_guard"] = (
                before_loss,
                lines_in.detach().clone(),
                init_canvas.detach().clone(),
            )

        cnt, sum_w, sum_w_err = compute_line_priority_stats(target, lines_in, weight_map, width=width)
        mean_w = sum_w / cnt.clamp_min(1.0)
        mean_err = sum_w_err / sum_w.clamp_min(1e-6)

        norm_w = _robust_norm01_1d(mean_w, 0.05, 0.95)
        norm_err = _robust_norm01_1d(mean_err, 0.05, 0.95)
        prio = norm_w - float(err_penalty) * norm_err

        prio_rank = torch.argsort(torch.argsort(prio)).float() / float(N - 1)
        cur_rank = torch.arange(N, device=lines_in.device, dtype=torch.float32) / float(N - 1)
        blend = (1.0 - float(strength)) * cur_rank + float(strength) * prio_rank
        perm = torch.argsort(blend)
        reordered = lines_in[perm].contiguous()

    if adapt_steps > 0:
        sub_ctx = PipelineContext(
            target=target,
            init_canvas=init_canvas,
            weight_map=weight_map,
            width=width,
            alpha=alpha,
            num_lines=N,
            extra=ctx.extra,
        )
        sub_ctx.lines = reordered
        out_lines = hard_color_refiner(
            sub_ctx,
            loss_fn,
            steps=int(adapt_steps),
            lr=float(adapt_lr),
            eval_every=int(adapt_steps),
        )
        ctx.init_canvas = sub_ctx.init_canvas
    else:
        out_lines = reordered

    with torch.no_grad():
        after_img = hard_render_lines(ctx.init_canvas, out_lines, width=width, alpha=alpha)
        after_loss = float(loss_fn(after_img, target, weight_map).item())
        after_psnr = -10.0 * math.log10(max(((after_img - target) ** 2).mean().item(), 1e-12))

    dt = time.perf_counter() - t0
    print(
        f"  [Refiner:layer_reorder] strength={strength:.2f} | "
        f"HardLoss {before_loss:.4f} -> {after_loss:.4f} | "
        f"Hard PSNR {before_psnr:.2f} -> {after_psnr:.2f} dB | {dt:.2f}s"
    )
    return out_lines
