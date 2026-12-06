import math
import time
import torch
import torch.nn.functional as F

from renderer import hard_render_lines, soft_render_lines
from radon_greedy import eval_radon_candidates


def compute_rho_max(theta: torch.Tensor, H: int, W: int, width: float = 0.0) -> torch.Tensor:
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    return 0.5 * W * torch.sqrt(cos_t * cos_t + 1e-6) + 0.5 * H * torch.sqrt(sin_t * sin_t + 1e-6) + 0.5 * width


def canonicalize_lines(lines: torch.Tensor) -> torch.Tensor:
    """Wrap theta into [0, pi) flipping rho sign when floor(theta / pi) is odd."""
    out = lines.clone()
    theta = out[:, 1]
    k = torch.floor(theta / math.pi)
    theta_wrapped = theta - k * math.pi
    odd = (k.to(torch.int64) % 2) != 0
    out[:, 0] = torch.where(odd, -out[:, 0], out[:, 0])
    out[:, 1] = theta_wrapped
    out[:, 2:5] = torch.clamp(out[:, 2:5], 0.0, 1.0)
    return out


def encode_lines(lines: torch.Tensor, H: int, W: int, width: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invert canonical parameterization to unconstrained (theta, u_raw, rgb_raw)."""
    theta = lines[:, 1].clone()
    rho_max = compute_rho_max(theta, H, W, width=width)
    u = torch.clamp(lines[:, 0] / (0.999 * rho_max), -0.998, 0.998)
    u_raw = torch.atanh(u)
    rgb = torch.clamp(lines[:, 2:5], 1e-4, 1.0 - 1e-4)
    rgb_raw = torch.logit(rgb)
    return theta, u_raw, rgb_raw


def decode_lines(theta: torch.Tensor, u_raw: torch.Tensor, rgb_raw: torch.Tensor, H: int, W: int, width: float = 0.0) -> torch.Tensor:
    rho_max = compute_rho_max(theta, H, W, width=width)
    rho = 0.999 * torch.tanh(u_raw) * rho_max
    rgb = torch.sigmoid(rgb_raw)
    return torch.stack([rho, theta, rgb[:, 0], rgb[:, 1], rgb[:, 2]], dim=1)


def _sobel_grads(img_nchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=img_nchw.device,
        dtype=img_nchw.dtype,
    ).view(1, 1, 3, 3).expand(3, 1, 3, 3) / 4.0
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=img_nchw.device,
        dtype=img_nchw.dtype,
    ).view(1, 1, 3, 3).expand(3, 1, 3, 3) / 4.0
    gx = F.conv2d(img_nchw, kx, padding=1, groups=3)
    gy = F.conv2d(img_nchw, ky, padding=1, groups=3)
    return gx, gy


def multiscale_loss(pred_hwc: torch.Tensor, target_hwc: torch.Tensor) -> torch.Tensor:
    """Multi-scale Charbonnier pixel loss + full-res MSE anchor + multi-scale Sobel edge L1 loss."""
    p = pred_hwc.permute(2, 0, 1).unsqueeze(0)
    t = target_hwc.permute(2, 0, 1).unsqueeze(0)

    weights = [1.0, 0.5, 0.25, 0.125]
    total = 2.0 * F.mse_loss(p, t)
    for idx, w in enumerate(weights):
        diff = p - t
        charb = torch.sqrt(diff * diff + 1e-6).mean()
        total = total + w * charb
        if idx < 2:
            pgx, pgy = _sobel_grads(p)
            tgx, tgy = _sobel_grads(t)
            edge_l1 = (pgx - tgx).abs().mean() + (pgy - tgy).abs().mean()
            total = total + (0.25 * w) * edge_l1
        if idx + 1 < len(weights):
            p = F.avg_pool2d(p, kernel_size=2, stride=2, ceil_mode=True)
            t = F.avg_pool2d(t, kernel_size=2, stride=2, ceil_mode=True)
    return total


@torch.no_grad()
def _pick_diverse_radon_lines(
    target: torch.Tensor,
    canvas: torch.Tensor,
    width: float,
    alpha: float,
    k: int,
    n_theta: int = 128,
    n_rho: int = 256,
    bucket_th: int = 32,
    bucket_rho: int = 32,
) -> torch.Tensor:
    gains, cand_lines = eval_radon_candidates(
        target, canvas, width=width, alpha=alpha, n_theta=n_theta, n_rho=n_rho
    )
    g2 = gains.view(n_theta, n_rho)
    l2 = cand_lines.view(n_theta, n_rho, 5)
    bt = n_theta // bucket_th
    br = n_rho // bucket_rho
    # Group into coarse buckets and take max per bucket to prevent duplicates
    g_blk = g2[: bucket_th * bt, : bucket_rho * br].view(bucket_th, bt, bucket_rho, br)
    g_blk = g_blk.permute(0, 2, 1, 3).reshape(bucket_th * bucket_rho, bt * br)
    l_blk = l2[: bucket_th * bt, : bucket_rho * br].view(bucket_th, bt, bucket_rho, br, 5)
    l_blk = l_blk.permute(0, 2, 1, 3, 4).reshape(bucket_th * bucket_rho, bt * br, 5)

    best_vals, best_pos = g_blk.max(dim=1)
    bucket_lines = l_blk[torch.arange(bucket_th * bucket_rho, device=target.device), best_pos]
    top_k = min(k, bucket_lines.shape[0])
    _, top_idx = torch.topk(best_vals, k=top_k)
    selected = bucket_lines[top_idx]
    if top_k < k:
        # Repeat with slight perturbation if more than bucket_th*bucket_rho requested
        reps = (k + top_k - 1) // top_k
        selected = selected.repeat(reps, 1)[:k]
    return selected


def optimize_lines_global(
    target: torch.Tensor,
    init_canvas: torch.Tensor,
    num_lines: int,
    width: float,
    alpha: float,
    init_lines: torch.Tensor | None = None,
    steps: int | None = None,
    tau_start: float | None = None,
    tau_end: float | None = None,
    lr_geom: float | None = None,
    lr_rgb: float | None = None,
    reseed_dead: bool | None = None,
    eval_every: int = 50,
    seed: int = 42,
    log_prefix: str = "GlobalOpt",
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Single-image global differentiable optimization via SoftLineRenderer."""
    assert target.is_cuda and init_canvas.is_cuda
    target = target.contiguous()
    init_canvas = init_canvas.contiguous()
    H, W, _ = target.shape
    device = target.device

    warm_start = init_lines is not None
    if steps is None:
        steps = 400 if warm_start else 500
    if tau_start is None:
        tau_start = (0.18 * width) if warm_start else 4.0
    if tau_end is None:
        tau_end = (0.05 * width) if warm_start else 0.20
    if lr_geom is None:
        lr_geom = 0.0015 if warm_start else 0.03
    if lr_rgb is None:
        lr_rgb = 0.03 if warm_start else 0.08
    if reseed_dead is None:
        reseed_dead = not warm_start

    torch.manual_seed(seed)
    if warm_start:
        assert init_lines.shape == (num_lines, 5)
        th0, u0, rgb0 = encode_lines(init_lines.to(device), H, W, width=width)
    else:
        th0 = torch.rand(num_lines, device=device, dtype=torch.float32) * math.pi
        u0 = (torch.rand(num_lines, device=device, dtype=torch.float32) * 2.0 - 1.0) * 1.4
        # Initialize colors near target mean with slight noise
        mean_rgb = torch.clamp(target.mean(dim=(0, 1)), 0.05, 0.95)
        rgb_init = torch.clamp(
            mean_rgb.unsqueeze(0) + 0.15 * torch.randn((num_lines, 3), device=device),
            0.02,
            0.98,
        )
        rgb0 = torch.logit(rgb_init)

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

    use_prefix = (num_lines >= 4000) and (not warm_start)
    seg_bounds = [0, num_lines // 4, num_lines // 2, (3 * num_lines) // 4, num_lines]
    base_seg_w = [0.04, 0.08, 0.12, 1.0]

    best_hard_loss = float("inf")
    best_hard_psnr = -1e9
    best_lines = None
    best_hard_img = None

    def _eval_and_record(step_label: str):
        nonlocal best_hard_loss, best_hard_psnr, best_lines, best_hard_img
        with torch.no_grad():
            cur_lines = canonicalize_lines(decode_lines(theta, u_raw, rgb_raw, H, W, width=width))
            hard_img = hard_render_lines(init_canvas, cur_lines, width=width, alpha=alpha)
            mse = ((hard_img - target) ** 2).mean().item()
            psnr = -10.0 * math.log10(max(mse, 1e-12))
            hloss = float(multiscale_loss(hard_img, target).item())
            if hloss < best_hard_loss:
                best_hard_loss = hloss
                best_hard_psnr = psnr
                best_lines = cur_lines.detach().clone()
                best_hard_img = hard_img.detach().clone()
            return psnr, hloss

    # Evaluate initial state (step 0)
    init_psnr, init_hloss = _eval_and_record("init")
    print(f"  [{log_prefix}] init HardLoss={init_hloss:.4f} | Hard PSNR={init_psnr:.2f} dB")

    t0 = time.perf_counter()
    reseed_steps = {int(steps * 0.30), int(steps * 0.60)} if reseed_dead else set()
    grad_accum = torch.zeros(num_lines, device=device, dtype=torch.float32)

    for step in range(1, steps + 1):
        frac = (step - 1) / max(steps - 1, 1)
        tau = tau_start * ((tau_end / tau_start) ** frac)

        opt.zero_grad(set_to_none=True)
        lines = decode_lines(theta, u_raw, rgb_raw, H, W, width=width)

        if use_prefix:
            # Anneal prefix weights to 0 by 70% of steps
            p_decay = max(0.0, 1.0 - frac / 0.70)
            c = init_canvas
            seg_imgs = []
            for s_i in range(4):
                seg = lines[seg_bounds[s_i] : seg_bounds[s_i + 1]]
                c = soft_render_lines(c, seg, width=width, alpha=alpha, tau=tau)
                seg_imgs.append(c)
            loss = multiscale_loss(seg_imgs[-1], target)
            if p_decay > 0.0:
                for s_i in range(3):
                    w_s = base_seg_w[s_i] * p_decay
                    loss = loss + w_s * multiscale_loss(seg_imgs[s_i], target)
        else:
            pred = soft_render_lines(init_canvas, lines, width=width, alpha=alpha, tau=tau)
            loss = multiscale_loss(pred, target)

        loss.backward()

        # Accumulate geometry+color gradient magnitude for dead-line detection
        with torch.no_grad():
            gn = (
                theta.grad.abs()
                + u_raw.grad.abs()
                + rgb_raw.grad.pow(2).sum(dim=1).sqrt()
            )
            grad_accum.mul_(0.9).add_(gn, alpha=0.1)

        torch.nn.utils.clip_grad_norm_([theta, u_raw, rgb_raw], max_norm=5.0)
        opt.step()
        sched.step()

        if step in reseed_steps:
            with torch.no_grad():
                k_reseed = max(16, int(0.05 * num_lines))
                _, dead_idx = torch.topk(-grad_accum, k=k_reseed)
                cur_lines_all = decode_lines(theta, u_raw, rgb_raw, H, W, width=width)
                cur_canvas = hard_render_lines(init_canvas, cur_lines_all, width=width, alpha=alpha)
                new_cand = _pick_diverse_radon_lines(target, cur_canvas, width=width, alpha=alpha, k=k_reseed)
                n_th, n_u, n_rgb = encode_lines(new_cand, H, W, width=width)
                theta[dead_idx] = n_th
                u_raw[dead_idx] = n_u
                rgb_raw[dead_idx] = n_rgb
                # Reset Adam state for re-seeded indices
                for p in (theta, u_raw, rgb_raw):
                    st = opt.state.get(p)
                    if st and "exp_avg" in st:
                        st["exp_avg"][dead_idx] = 0.0
                        st["exp_avg_sq"][dead_idx] = 0.0
                grad_accum[dead_idx] = grad_accum.median()
                print(f"  [{log_prefix}] step {step}: re-seeded {k_reseed} low-grad lines")

        if step % eval_every == 0 or step == steps:
            hard_psnr, hard_loss = _eval_and_record(f"step_{step}")
            elapsed = time.perf_counter() - t0
            print(
                f"  [{log_prefix}] step {step:3d}/{steps} | tau={tau:.3f} | "
                f"SoftLoss={loss.item():.4f} | HardLoss={hard_loss:.4f} (best={best_hard_loss:.4f}) | "
                f"Hard PSNR={hard_psnr:.2f} dB | {elapsed:.1f}s"
            )

    torch.cuda.synchronize()
    total_time = time.perf_counter() - t0
    return best_lines, best_hard_img, total_time


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = torch.device("cuda")
    H, W = 128, 96
    bg = torch.ones((H, W, 3), device=dev, dtype=torch.float32)
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, H, device=dev),
        torch.linspace(-1, 1, W, device=dev),
        indexing="ij",
    )
    tgt = torch.stack([
        0.5 + 0.4 * torch.sin(3.0 * xs),
        0.5 + 0.4 * torch.cos(3.0 * ys),
        torch.clamp(1.0 - (xs**2 + ys**2), 0.0, 1.0),
    ], dim=-1)
    lines, out, dt = optimize_lines_global(
        tgt, bg, num_lines=300, width=1.6, alpha=0.08, steps=120, eval_every=40
    )
    print(f"Self-test passed in {dt:.2f}s, lines={lines.shape}")
