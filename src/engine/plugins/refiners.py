import math
import time
import torch

from renderer import hard_render_lines, soft_render_lines
from optimize import canonicalize_lines, decode_lines, encode_lines
from engine.registry import register_refiner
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
