import math
import time
import torch
import torch.nn.functional as F

from engine.registry import get_initializer, register_config_resolver
from engine.types import PipelineContext, PluginSpec, Recipe
from export import compute_weighted_ssim
from renderer import hard_render_lines


def _hit_fraction(w: float, H: int, W: int) -> float:
    """Cauchy-Crofton expected fraction of canvas pixels hit per line."""
    return math.pi * float(w) / (2.0 * (H + W))


def _cap_n(
    w: float,
    alpha: float,
    H: int,
    W: int,
    max_tau: float = 3.6,
    min_n: int = 3000,
    max_n: int = 40000,
) -> int:
    f = max(_hit_fraction(w, H, W) * float(alpha), 1e-8)
    return min(max_n, max(min_n, int(round(max_tau / f))))


def _downsample_for_probe(
    target: torch.Tensor,
    weight_map: torch.Tensor,
    probe_long_edge: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    H, W, _ = target.shape
    scale = probe_long_edge / float(max(H, W))
    if scale >= 0.99:
        wn = weight_map / torch.clamp(weight_map.mean(), min=1e-6)
        return target, wn
    Hp = max(32, int(round(H * scale)))
    Wp = max(32, int(round(W * scale)))
    t_nchw = target.permute(2, 0, 1).unsqueeze(0)
    t_p = (
        F.interpolate(t_nchw, size=(Hp, Wp), mode="bilinear", align_corners=False, antialias=True)
        .squeeze(0)
        .permute(1, 2, 0)
        .clamp(0.0, 1.0)
        .contiguous()
    )
    w_p = (
        F.interpolate(weight_map.unsqueeze(0).unsqueeze(0), size=(Hp, Wp), mode="bilinear", align_corners=False)
        .squeeze(0)
        .squeeze(0)
        .contiguous()
    )
    w_p = (w_p / torch.clamp(w_p.mean(), min=1e-6)).contiguous()
    return t_p, w_p


def _evaluate_probe_candidates(
    target: torch.Tensor,
    weight_map: torch.Tensor,
    bg_rgb: tuple[float, float, float],
    candidates: list[dict],
    probe_long_edge: int = 256,
    n_penalty_coef: float = 0.025,
) -> tuple[dict, list[dict]]:
    """Run fast low-res Radon proxy probes on candidate (w, alpha, N_probe, N_est) configs."""
    t_p, w_p = _downsample_for_probe(target, weight_map, probe_long_edge=probe_long_edge)
    Hp, Wp, _ = t_p.shape
    init_p = (
        torch.tensor(bg_rgb, device=t_p.device, dtype=torch.float32)
        .view(1, 1, 3)
        .expand(Hp, Wp, 3)
        .contiguous()
    )
    wn_p = (w_p / torch.clamp(w_p.mean(), min=1e-6)).unsqueeze(-1)
    init_fn = get_initializer("radon_batch_nms")
    fixed_stop = PluginSpec("fixed_n")

    scored = []
    for idx, cand in enumerate(candidates):
        ctx_p = PipelineContext(
            target=t_p,
            init_canvas=init_p,
            weight_map=w_p,
            width=float(cand["w_probe"]),
            alpha=float(cand["alpha_probe"]),
            num_lines=int(cand["n_probe"]),
        )
        lines_p = init_fn(
            ctx_p,
            stopper_spec=fixed_stop,
            seed=42 + idx,
            log_every=0,
        )
        hard_p = hard_render_lines(init_p, lines_p, width=float(cand["w_probe"]), alpha=float(cand["alpha_probe"]))
        diff = hard_p - t_p
        f_mse = float(((diff * diff) * wn_p).mean().item())
        f_psnr = -10.0 * math.log10(max(f_mse, 1e-12))
        f_ssim = compute_weighted_ssim(hard_p, t_p, w_p)
        n_est = max(1, int(cand["n_est"]))
        score = f_ssim + 0.015 * f_psnr - n_penalty_coef * math.log10(max(n_est / 10000.0, 0.5))
        entry = {
            **cand,
            "probe_focus_psnr": round(f_psnr, 3),
            "probe_focus_ssim": round(f_ssim, 4),
            "score": round(score, 5),
        }
        scored.append(entry)

    best = max(scored, key=lambda x: x["score"])
    return best, scored


@register_config_resolver("fixed")
def fixed_config_resolver(target, weight_map, recipe: Recipe, **kwargs) -> tuple[float, float, int]:
    """Validate and return user-specified (width, alpha, num_lines)."""
    if recipe.width is None or recipe.alpha is None or recipe.num_lines is None:
        raise ValueError(
            "ConfigResolver 'fixed' requires width, alpha, and num_lines to all be specified."
        )
    w = float(recipe.width)
    a = float(recipe.alpha)
    n = int(recipe.num_lines)
    if w <= 0.0 or not (0.0 < a <= 1.0) or n < 0:
        raise ValueError(f"Invalid line config: width={w}, alpha={a}, num_lines={n}")
    return w, a, n


@register_config_resolver("optical_auto")
def optical_auto_resolver(
    target: torch.Tensor,
    weight_map: torch.Tensor,
    recipe: Recipe,
    probe_long_edge: int = 256,
    max_tau: float = 3.6,
    n_penalty_coef: float = 0.025,
    **kwargs,
) -> tuple[float, float, int, dict]:
    """Resolve any combination of (width, alpha, num_lines) with optical depth scaling & 256px probes."""
    H, W, _ = target.shape
    scale = max(H, W) / 512.0
    Lp = min(max(H, W), probe_long_edge)
    scale_p = Lp / float(max(H, W))
    Hp_approx = max(32, int(round(H * scale_p)))
    Wp_approx = max(32, int(round(W * scale_p)))

    has_w = recipe.width is not None
    has_a = recipe.alpha is not None
    has_n = recipe.num_lines is not None

    # Mode 1: All three specified -> strictly lock
    if has_w and has_a and has_n:
        w, a, n = float(recipe.width), float(recipe.alpha), int(recipe.num_lines)
        meta = {"mode": "M1_all_locked", "num_lines_locked": True, "width": w, "alpha": a, "num_lines": n}
        return w, a, n, meta

    # Mode 2: (w, alpha) locked, N=None -> optical safety ceiling + marginal_gain early stopping
    if has_w and has_a and not has_n:
        w, a = float(recipe.width), float(recipe.alpha)
        n_cap = _cap_n(w, a, H, W, max_tau=max_tau)
        meta = {
            "mode": "M2_wa_locked_auto_n",
            "num_lines_locked": False,
            "width": w,
            "alpha": a,
            "n_cap": n_cap,
        }
        print(f"  [Resolver:optical_auto] Mode 2: locked (w={w:.2f}, alpha={a:.3f}), ceiling N_cap={n_cap}")
        return w, a, n_cap, meta

    t0 = time.perf_counter()
    candidates: list[dict] = []

    # Mode 2b: N locked, at least one of (w, alpha) is None
    if has_n:
        n_locked = int(recipe.num_lines)
        num_lines_locked = True
        if has_w and not has_a:
            w = float(recipe.width)
            a_opt = 2.2 / max(n_locked * _hit_fraction(w, H, W), 1e-8)
            alphas = [max(0.015, min(0.25, a_opt * m)) for m in (0.75, 1.0, 1.3)]
            pairs = [(w, round(a, 4)) for a in alphas]
        elif not has_w and has_a:
            a = float(recipe.alpha)
            w_opt = (2.2 * 2.0 * (H + W)) / max(math.pi * n_locked * a, 1e-8)
            widths = [max(0.8 * scale, min(3.5 * scale, w_opt * m)) for m in (0.75, 1.0, 1.3)]
            pairs = [(round(w, 3), a) for w in widths]
        else:
            # Both w and alpha None with fixed N: span widths and match tau in [1.9, 2.2, 2.5]
            base_ws = [1.0 * scale, 1.35 * scale, 1.75 * scale, 2.2 * scale]
            taus = [2.4, 2.2, 2.0, 1.9]
            pairs = []
            for w, tau in zip(base_ws, taus):
                a = max(0.015, min(0.22, tau / max(n_locked * _hit_fraction(w, H, W), 1e-8)))
                pairs.append((round(w, 3), round(a, 4)))

        for w, a in pairs:
            w_p = max(0.85, w)
            n_p = min(n_locked, 10000)
            a_p = min(0.25, a * (n_locked / max(n_p, 1)) * (_hit_fraction(w, H, W) / max(_hit_fraction(w_p, Hp_approx, Wp_approx), 1e-8)))
            candidates.append(
                {
                    "w": float(w),
                    "alpha": float(a),
                    "w_probe": float(w_p),
                    "alpha_probe": float(max(0.01, a_p)),
                    "n_probe": int(n_p),
                    "n_est": int(n_locked),
                }
            )
        mode_name = "M2b_n_locked_probe_wa"
        n_penalty = 0.0  # N is fixed, no need to penalize N_est

    # Mode 3 (and partial w/alpha with N=None): 256px probe to pick (w*, alpha*), then N_cap + auto-stop
    else:
        num_lines_locked = False
        if has_w and not has_a:
            w = float(recipe.width)
            pairs = [(w, a) for a in (0.03, 0.04, 0.055, 0.08)]
            mode_name = "M3_w_locked_probe_a"
        elif not has_w and has_a:
            a = float(recipe.alpha)
            pairs = [(round(bw * scale, 3), a) for bw in (1.0, 1.3, 1.6, 2.0)]
            mode_name = "M3_a_locked_probe_w"
        else:
            pairs = [
                (round(1.0 * scale, 3), 0.035),
                (round(1.3 * scale, 3), 0.040),
                (round(1.6 * scale, 3), 0.040),
                (round(2.0 * scale, 3), 0.050),
            ]
            mode_name = "M3_full_auto"

        for w, a in pairs:
            w_p = max(0.85, w)
            f_p = _hit_fraction(w_p, Hp_approx, Wp_approx)
            n_p = min(14000, max(2000, int(round(2.1 / max(f_p * a, 1e-8)))))
            n_est = int(round(2.2 / max(_hit_fraction(w, H, W) * a, 1e-8)))
            candidates.append(
                {
                    "w": float(w),
                    "alpha": float(a),
                    "w_probe": float(w_p),
                    "alpha_probe": float(a),
                    "n_probe": int(n_p),
                    "n_est": int(n_est),
                }
            )
        n_penalty = n_penalty_coef

    probe_bg_rgb = tuple(float(x) for x in (kwargs.get("bg_rgb_override") or recipe.bg_rgb))
    best, scored = _evaluate_probe_candidates(
        target,
        weight_map,
        probe_bg_rgb,
        candidates,
        probe_long_edge=probe_long_edge,
        n_penalty_coef=n_penalty,
    )
    probe_s = time.perf_counter() - t0
    w_star = float(best["w"])
    a_star = float(best["alpha"])
    n_out = int(recipe.num_lines) if has_n else _cap_n(w_star, a_star, H, W, max_tau=max_tau)

    print(
        f"  [Resolver:optical_auto] {mode_name} ({probe_s:.2f}s): "
        + " | ".join(
            f"(w={c['w']},a={c['alpha']})->score={c['score']:.4f}(F-SSIM={c['probe_focus_ssim']:.3f})"
            for c in scored
        )
    )
    print(f"  [Resolver:optical_auto] Picked w*={w_star}, alpha*={a_star}, N={'cap '+str(n_out) if not has_n else n_out}")

    meta = {
        "mode": mode_name,
        "num_lines_locked": num_lines_locked,
        "width": w_star,
        "alpha": a_star,
        "n_cap": n_out,
        "probe_seconds": round(probe_s, 3),
        "candidates": scored,
    }
    return w_star, a_star, n_out, meta
