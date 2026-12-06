import math
import time
import torch

from renderer import (
    compute_line_contributions,
    hard_render_colors,
    hard_render_lines,
    soft_render_lines,
)
from optimize import canonicalize_lines, decode_lines, encode_lines
from engine.registry import get_initializer, register_refiner
from engine.types import PipelineContext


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
    lr_geom: float = 0.0015,
    lr_rgb: float = 0.03,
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
        tau_start = 0.18 * width
    if tau_end is None:
        tau_end = 0.05 * width

    th0, u0, rgb0 = encode_lines(lines_in.to(device), H, W, width=width)
    theta = th0.clone().detach().requires_grad_(True)
    u_raw = u0.clone().detach().requires_grad_(True)
    rgb_raw = rgb0.clone().detach().requires_grad_(True)

    opt = torch.optim.Adam(
        [
            {"params": [theta, u_raw], "lr": lr_geom},
            {"params": [rgb_raw], "lr": lr_rgb},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    best_hard_loss = float("inf")
    best_lines = None

    def _eval_and_record():
        nonlocal best_hard_loss, best_lines
        with torch.no_grad():
            cur = canonicalize_lines(decode_lines(theta, u_raw, rgb_raw, H, W, width=width))
            hard_img = hard_render_lines(init_canvas, cur, width=width, alpha=alpha)
            mse = ((hard_img - target) ** 2).mean().item()
            psnr = -10.0 * math.log10(max(mse, 1e-12))
            hloss = float(loss_fn(hard_img, target, weight_map).item())
            if hloss < best_hard_loss:
                best_hard_loss = hloss
                best_lines = cur.detach().clone()
            return psnr, hloss

    init_psnr, init_hloss = _eval_and_record()
    print(f"  [Refiner:soft_joint] init HardLoss={init_hloss:.4f} | Hard PSNR={init_psnr:.2f} dB")

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        frac = (step - 1) / max(steps - 1, 1)
        tau = tau_start * ((tau_end / tau_start) ** frac)

        opt.zero_grad(set_to_none=True)
        cur_lines = decode_lines(theta, u_raw, rgb_raw, H, W, width=width)
        pred = soft_render_lines(init_canvas, cur_lines, width=width, alpha=alpha, tau=tau)
        loss = loss_fn(pred, target, weight_map)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([theta, u_raw, rgb_raw], max_norm=5.0)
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
    return best_lines


@register_refiner("hard_color")
def hard_color_refiner(
    ctx: PipelineContext,
    loss_fn,
    steps: int = 150,
    lr: float = 0.08,
    eval_every: int = 50,
    **kwargs,
) -> torch.Tensor:
    """Exact strict hard-cutoff global color optimization (fixed geometry, zero checkpoints)."""
    target = ctx.target
    init_canvas = ctx.init_canvas
    weight_map = ctx.weight_map
    width = ctx.width
    alpha = ctx.alpha
    lines_in = canonicalize_lines(ctx.lines.to(target.device))

    geom = lines_in[:, :2].detach().contiguous()
    rgb_init = torch.clamp(lines_in[:, 2:5], 1e-4, 1.0 - 1e-4)
    rgb_raw = torch.logit(rgb_init).detach().requires_grad_(True)

    opt = torch.optim.Adam([rgb_raw], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.005)

    best_loss = float("inf")
    best_rgb = lines_in[:, 2:5].detach().clone()

    def _eval_and_record():
        nonlocal best_loss, best_rgb
        with torch.no_grad():
            rgb_cur = torch.sigmoid(rgb_raw)
            hard_img = hard_render_colors(init_canvas, geom, rgb_cur, width=width, alpha=alpha)
            mse = ((hard_img - target) ** 2).mean().item()
            psnr = -10.0 * math.log10(max(mse, 1e-12))
            hloss = float(loss_fn(hard_img, target, weight_map).item())
            if hloss < best_loss:
                best_loss = hloss
                best_rgb = rgb_cur.detach().clone()
            return psnr, hloss

    init_psnr, init_hloss = _eval_and_record()
    print(f"  [Refiner:hard_color] init HardLoss={init_hloss:.4f} | Hard PSNR={init_psnr:.2f} dB")

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        rgb_cur = torch.sigmoid(rgb_raw)
        pred = hard_render_colors(init_canvas, geom, rgb_cur, width=width, alpha=alpha)
        loss = loss_fn(pred, target, weight_map)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([rgb_raw], max_norm=5.0)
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
    return torch.cat([geom, best_rgb], dim=1)


@register_refiner("dead_line_reseed")
@torch.no_grad()
def dead_line_reseed_refiner(
    ctx: PipelineContext,
    loss_fn,
    prune_ratio: float = 0.10,
    batch_schedule: tuple[int, int, int] = (4, 8, 16),
    seed: int = 123,
    **kwargs,
) -> torch.Tensor:
    """Prune lowest transmittance-weighted lines and re-seed fresh lines on the surviving residual."""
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

    scores = compute_line_contributions(init_canvas, lines_in, weight_map, width=width, alpha=alpha)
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
    init_fn = get_initializer("radon_batch_nms")
    fresh = init_fn(sub_ctx, batch_schedule=batch_schedule, seed=seed, log_every=0)
    out_lines = torch.cat([surviving, fresh], dim=0).contiguous()

    after_img = hard_render_lines(init_canvas, out_lines, width=width, alpha=alpha)
    after_psnr = -10.0 * math.log10(max(((after_img - target) ** 2).mean().item(), 1e-12))
    after_loss = float(loss_fn(after_img, target, weight_map).item())
    dt = time.perf_counter() - t0
    print(
        f"  [Refiner:dead_line_reseed] pruned {k_prune}/{N} ({100*prune_ratio:.0f}%) | "
        f"HardLoss {before_loss:.4f} -> {after_loss:.4f} | "
        f"Hard PSNR {before_psnr:.2f} -> {after_psnr:.2f} dB | {dt:.2f}s"
    )
    return out_lines
