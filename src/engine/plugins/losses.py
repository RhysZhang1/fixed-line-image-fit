import torch
import torch.nn.functional as F
from engine.registry import get_loss, register_loss
from engine.types import PluginSpec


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


@register_loss("charb_mse")
def charb_mse_loss(
    pred_hwc: torch.Tensor,
    target_hwc: torch.Tensor,
    weight_map: torch.Tensor | None = None,
    mse_weight: float = 2.0,
    **kwargs,
) -> torch.Tensor:
    """Weighted multi-scale Charbonnier pixel loss + full-resolution MSE anchor."""
    p = pred_hwc.permute(2, 0, 1).unsqueeze(0)
    t = target_hwc.permute(2, 0, 1).unsqueeze(0)
    w_map = (
        weight_map.view(1, 1, *weight_map.shape)
        if weight_map is not None
        else torch.ones((1, 1, pred_hwc.shape[0], pred_hwc.shape[1]), device=p.device, dtype=p.dtype)
    )
    wn0 = w_map / torch.clamp(w_map.mean(), min=1e-6)

    diff0 = p - t
    total = mse_weight * ((diff0 * diff0) * wn0).mean()

    scales = [1.0, 0.5, 0.25, 0.125]
    cur_w = w_map
    for idx, sw in enumerate(scales):
        diff = p - t
        wn = cur_w / torch.clamp(cur_w.mean(), min=1e-6)
        charb = (torch.sqrt(diff * diff + 1e-6) * wn).mean()
        total = total + sw * charb
        if idx + 1 < len(scales):
            p = F.avg_pool2d(p, kernel_size=2, stride=2, ceil_mode=True)
            t = F.avg_pool2d(t, kernel_size=2, stride=2, ceil_mode=True)
            cur_w = F.avg_pool2d(cur_w, kernel_size=2, stride=2, ceil_mode=True)
    return total


@register_loss("sobel_edge")
def sobel_edge_loss(
    pred_hwc: torch.Tensor,
    target_hwc: torch.Tensor,
    weight_map: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """Weighted multi-scale Sobel gradient L1 loss (scales 1x and 1/2x)."""
    p = pred_hwc.permute(2, 0, 1).unsqueeze(0)
    t = target_hwc.permute(2, 0, 1).unsqueeze(0)
    w_map = (
        weight_map.view(1, 1, *weight_map.shape)
        if weight_map is not None
        else torch.ones((1, 1, pred_hwc.shape[0], pred_hwc.shape[1]), device=p.device, dtype=p.dtype)
    )

    total = 0.0
    for idx, sw in enumerate([1.0, 0.5]):
        wn = w_map / torch.clamp(w_map.mean(), min=1e-6)
        pgx, pgy = _sobel_grads(p)
        tgx, tgy = _sobel_grads(t)
        edge_l1 = (((pgx - tgx).abs() + (pgy - tgy).abs()) * wn).mean()
        total = total + sw * edge_l1
        if idx == 0:
            p = F.avg_pool2d(p, kernel_size=2, stride=2, ceil_mode=True)
            t = F.avg_pool2d(t, kernel_size=2, stride=2, ceil_mode=True)
            w_map = F.avg_pool2d(w_map, kernel_size=2, stride=2, ceil_mode=True)
    return total


def build_composite_loss(loss_specs: list[PluginSpec]):
    resolved = []
    for spec in loss_specs:
        fn = get_loss(spec.name)
        params = dict(spec.params)
        w = float(params.pop("weight", 1.0))
        resolved.append((fn, w, params))

    def _loss_fn(pred_hwc: torch.Tensor, target_hwc: torch.Tensor, weight_map: torch.Tensor | None):
        acc = 0.0
        for fn, w, params in resolved:
            acc = acc + w * fn(pred_hwc, target_hwc, weight_map=weight_map, **params)
        return acc

    return _loss_fn
