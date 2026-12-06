import math
import torch

from engine.registry import get_stopper, register_stopper


@register_stopper("fixed_n")
def fixed_n_stopper(current_n: int, target_n: int, **kwargs) -> bool:
    """Stop only once current_n reaches target_n."""
    return current_n >= target_n


@register_stopper("marginal_gain")
def marginal_gain_stopper(
    current_n: int,
    target_n: int,
    canvas: torch.Tensor,
    target: torch.Tensor,
    weight_map: torch.Tensor,
    width: float = 1.6,
    alpha: float = 0.04,
    state: dict | None = None,
    extra: dict | None = None,
    check_every: int = 1000,
    min_tau: float = 0.60,
    min_gain_per_1k: float = 0.06,
    patience: int = 2,
    **kwargs,
) -> bool:
    """Stop early when weighted subject Focus-PSNR gain per 1k lines falls below threshold."""
    if current_n >= target_n:
        return True
    if state is None:
        state = {}

    next_check = state.get("next_check_n", check_every)
    if current_n < next_check:
        return False

    H, W, _ = target.shape
    f_hit = math.pi * float(width) / (2.0 * (H + W))
    min_lines = max(2500, int(round(min_tau / max(f_hit * float(alpha), 1e-8))))

    wn = (weight_map / torch.clamp(weight_map.mean(), min=1e-6)).unsqueeze(-1)
    diff = canvas - target
    f_mse = float(((diff * diff) * wn).mean().item())
    f_psnr = -10.0 * math.log10(max(f_mse, 1e-12))

    stopped = False
    if "last_psnr" in state:
        delta_n = max(1, current_n - state["last_n"])
        gain_per_1k = (f_psnr - state["last_psnr"]) * (1000.0 / delta_n)
        if current_n >= min_lines:
            if gain_per_1k < min_gain_per_1k:
                state["low_count"] = state.get("low_count", 0) + 1
            else:
                state["low_count"] = 0
            if state["low_count"] >= patience:
                print(
                    f"  [Stopper:marginal_gain] Early stop at N={current_n}/{target_n} | "
                    f"Focus-PSNR={f_psnr:.2f} dB | gain/1k={gain_per_1k:.3f} dB < {min_gain_per_1k}"
                )
                if extra is not None:
                    extra["early_stopped_n"] = int(current_n)
                    extra["early_stop_focus_psnr"] = float(f_psnr)
                    extra["early_stop_gain_per_1k"] = float(gain_per_1k)
                stopped = True

    state["last_psnr"] = f_psnr
    state["last_n"] = current_n
    state["next_check_n"] = ((current_n // check_every) + 1) * check_every
    return stopped


@register_stopper("auto")
def auto_stopper(**kwargs) -> bool:
    """Delegate to fixed_n when num_lines was locked by user, otherwise marginal_gain."""
    extra = kwargs.get("extra") or {}
    if extra.get("num_lines_locked", True):
        return get_stopper("fixed_n")(**kwargs)
    return get_stopper("marginal_gain")(**kwargs)
