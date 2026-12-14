import torch
import torch.nn.functional as F

from engine.registry import register_background
from engine.types import Recipe


def _downsample_for_bg(
    target: torch.Tensor,
    weight_map: torch.Tensor,
    size: int = 64,
    border_boost: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Downsample target and build normalized inverse-focus background weights."""
    small_t = (
        F.interpolate(
            target.permute(2, 0, 1).unsqueeze(0),
            size=(size, size),
            mode="bilinear",
            align_corners=False,
        )[0]
        .permute(1, 2, 0)
        .reshape(-1, 3)
    )
    small_w = F.interpolate(
        weight_map.unsqueeze(0).unsqueeze(0),
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    )[0, 0]

    w_bg = 1.0 / small_w.clamp_min(0.15)
    if border_boost != 1.0 and size >= 6:
        ring = torch.ones_like(w_bg)
        ring[:2, :] = border_boost
        ring[-2:, :] = border_boost
        ring[:, :2] = border_boost
        ring[:, -2:] = border_boost
        w_bg = w_bg * ring

    w_flat = w_bg.reshape(-1)
    w_flat = w_flat / w_flat.sum().clamp_min(1e-8)
    return small_t, w_flat


def _weighted_geometric_median(pts: torch.Tensor, w: torch.Tensor, steps: int = 15) -> torch.Tensor:
    """Deterministic Weiszfeld weighted L1 geometric median on (P, 3) points."""
    cur = (pts * w.unsqueeze(-1)).sum(dim=0)
    for _ in range(steps):
        dist = torch.sqrt(((pts - cur.unsqueeze(0)) ** 2).sum(dim=-1) + 1e-6)
        inv_d = w / dist
        cur = (pts * inv_d.unsqueeze(-1)).sum(dim=0) / inv_d.sum().clamp_min(1e-8)
    return cur


@register_background("fixed")
@torch.no_grad()
def fixed_background(
    target: torch.Tensor,
    weight_map: torch.Tensor,
    recipe: Recipe,
    **kwargs,
) -> tuple[tuple[float, float, float], dict]:
    """Use fixed user-specified recipe.bg_rgb with background optimization disabled."""
    bg = tuple(float(x) for x in recipe.bg_rgb)
    return bg, {"mode": "fixed", "optimize_bg": False}


@register_background("median")
@torch.no_grad()
def median_background(
    target: torch.Tensor,
    weight_map: torch.Tensor,
    recipe: Recipe,
    **kwargs,
) -> tuple[tuple[float, float, float], dict]:
    """Estimate static background via inverse-focus weighted Weiszfeld geometric median."""
    pts, w = _downsample_for_bg(target, weight_map, size=64, border_boost=1.0)
    med = torch.clamp(_weighted_geometric_median(pts, w, steps=15), 0.02, 0.98)
    bg = tuple(float(x) for x in med.tolist())
    print(f"  [Background:median] Estimated static bg_rgb=({bg[0]:.3f}, {bg[1]:.3f}, {bg[2]:.3f})")
    return bg, {"mode": "median", "init_bg_rgb": bg, "optimize_bg": False}


@register_background("adaptive")
@torch.no_grad()
def adaptive_background(
    target: torch.Tensor,
    weight_map: torch.Tensor,
    recipe: Recipe,
    optimize: bool = True,
    max_drift: float = 0.06,
    **kwargs,
) -> tuple[tuple[float, float, float], dict]:
    """Dominant-cluster inverse-focus background initialization + bounded joint optimization."""
    pts, w = _downsample_for_bg(target, weight_map, size=64, border_boost=2.0)

    luma = 0.299 * pts[:, 0] + 0.587 * pts[:, 1] + 0.114 * pts[:, 2]
    order = torch.argsort(luma)
    n_pts = pts.shape[0]
    init_idx = torch.tensor(
        [
            int(0.15 * (n_pts - 1)),
            int(0.50 * (n_pts - 1)),
            int(0.85 * (n_pts - 1)),
        ],
        device=pts.device,
        dtype=torch.long,
    )
    centers = pts[order[init_idx]].clone()  # (3, 3)

    assign = torch.zeros(n_pts, device=pts.device, dtype=torch.long)
    for _ in range(12):
        dists = ((pts.unsqueeze(1) - centers.unsqueeze(0)) ** 2).sum(dim=-1)
        assign = dists.argmin(dim=1)
        for k in range(3):
            mask = assign == k
            wk = w[mask]
            wsum = wk.sum()
            if float(wsum.item()) > 1e-8:
                centers[k] = (pts[mask] * wk.unsqueeze(-1)).sum(dim=0) / wsum

    cluster_mass = torch.zeros(3, device=pts.device, dtype=torch.float32)
    for k in range(3):
        cluster_mass[k] = w[assign == k].sum()

    best_k = int(cluster_mass.argmax().item())
    best_share = float(cluster_mass[best_k].item())
    if best_share >= 0.42:
        bg_vec = centers[best_k]
        src_tag = f"cluster_share={best_share:.2f}"
    else:
        bg_vec = _weighted_geometric_median(pts, w, steps=15)
        src_tag = f"median_fallback, max_share={best_share:.2f}"

    bg_vec = torch.clamp(bg_vec, 0.02, 0.98)
    bg = tuple(float(x) for x in bg_vec.tolist())
    print(f"  [Background:adaptive] Initialized dominant bg_rgb=({bg[0]:.3f}, {bg[1]:.3f}, {bg[2]:.3f}) ({src_tag})")
    meta = {
        "mode": "adaptive",
        "init_bg_rgb": bg,
        "cluster_share": round(best_share, 4),
        "optimize_bg": bool(optimize),
        "bg_max_drift": float(max_drift),
    }
    return bg, meta
