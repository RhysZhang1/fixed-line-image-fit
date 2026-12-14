import math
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


def _srgb_to_oklab_nchw(img: torch.Tensor) -> torch.Tensor:
    c = torch.clamp(img, 0.0, 1.0)
    lin = torch.where(
        c <= 0.04045,
        c / 12.92,
        torch.pow((c.clamp_min(0.04045) + 0.055) / 1.055, 2.4),
    )
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = torch.sign(l) * torch.pow(l.abs() + 1e-6, 1.0 / 3.0)
    m_ = torch.sign(m) * torch.pow(m.abs() + 1e-6, 1.0 / 3.0)
    s_ = torch.sign(s) * torch.pow(s.abs() + 1e-6, 1.0 / 3.0)

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ok = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return torch.cat([L, a, b_ok], dim=1)


@register_loss("oklab_color")
def oklab_color_loss(
    pred_hwc: torch.Tensor,
    target_hwc: torch.Tensor,
    weight_map: torch.Tensor | None = None,
    chroma_weight: float = 1.5,
    **kwargs,
) -> torch.Tensor:
    """Weighted multi-scale OKLab perceptual color loss."""
    p = pred_hwc.permute(2, 0, 1).unsqueeze(0)
    t = target_hwc.permute(2, 0, 1).unsqueeze(0)
    w_map = (
        weight_map.view(1, 1, *weight_map.shape)
        if weight_map is not None
        else torch.ones((1, 1, pred_hwc.shape[0], pred_hwc.shape[1]), device=p.device, dtype=p.dtype)
    )

    ch_w = torch.tensor([1.0, chroma_weight, chroma_weight], device=p.device, dtype=p.dtype).view(1, 3, 1, 1)
    scales = [1.0, 0.5, 0.25]
    total = 0.0
    for idx, sw in enumerate(scales):
        p_ok = _srgb_to_oklab_nchw(p)
        t_ok = _srgb_to_oklab_nchw(t)
        diff = p_ok - t_ok
        wn = w_map / torch.clamp(w_map.mean(), min=1e-6)
        charb = (torch.sqrt(diff * diff + 1e-6) * ch_w * wn).mean()
        total = total + sw * charb
        if idx + 1 < len(scales):
            p = F.avg_pool2d(p, kernel_size=2, stride=2, ceil_mode=True)
            t = F.avg_pool2d(t, kernel_size=2, stride=2, ceil_mode=True)
            w_map = F.avg_pool2d(w_map, kernel_size=2, stride=2, ceil_mode=True)
    return total


_DINOV2_CACHE = {"model": None, "tgt_key": None, "tgt_feats": None}


def _get_dinov2_model(ckpt_path: str, device: torch.device):
    if _DINOV2_CACHE["model"] is None:
        import timm

        model = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=False, dynamic_img_size=True)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "register_tokens" in sd:
            sd["reg_token"] = sd.pop("register_tokens")
        if sd["pos_embed"].shape[1] == model.pos_embed.shape[1] + 1:
            sd["cls_token"] = sd["cls_token"] + sd["pos_embed"][:, :1, :]
            sd["pos_embed"] = sd["pos_embed"][:, 1:, :]
        model.load_state_dict(sd, strict=False)
        model = model.to(device=device, dtype=torch.bfloat16).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _DINOV2_CACHE["model"] = model
    else:
        model = _DINOV2_CACHE["model"]
        first_param = next(model.parameters(), None)
        if first_param is not None and first_param.device != torch.device(device):
            model.to(device)
    return _DINOV2_CACHE["model"]


def offload_dinov2_loss_cache() -> int:
    """Move cached DINOv2 perceptual loss backbone to CPU and drop cached target features."""
    moved = 0
    model = _DINOV2_CACHE.get("model")
    if model is not None:
        first_param = next(model.parameters(), None)
        if first_param is None or first_param.device.type != "cpu":
            model.to("cpu")
            moved = 1
    _DINOV2_CACHE["tgt_feats"] = None
    _DINOV2_CACHE["tgt_key"] = None
    return moved


def restore_dinov2_loss_cache(device: str | torch.device = "cuda") -> int:
    """Move cached DINOv2 perceptual loss backbone back to CUDA."""
    model = _DINOV2_CACHE.get("model")
    if model is None:
        return 0
    target_dev = torch.device(device)
    first_param = next(model.parameters(), None)
    if first_param is None or first_param.device != target_dev:
        model.to(target_dev)
        return 1
    return 0


@register_loss("dinov2_perceptual")
def dinov2_perceptual_loss(
    pred_hwc: torch.Tensor,
    target_hwc: torch.Tensor,
    weight_map: torch.Tensor | None = None,
    ckpt_path: str = "models/DINOv2/dinov2_vitb14_reg4_pretrain.pth",
    long_edge: int = 280,
    **kwargs,
) -> torch.Tensor:
    """Lightweight frozen DINOv2 ViT-B/14 reg4 patch cosine perceptual loss."""
    model = _get_dinov2_model(ckpt_path, pred_hwc.device)
    H, W, _ = target_hwc.shape
    scale = long_edge / max(H, W)
    nh = max(14, int(round((H * scale) / 14)) * 14)
    nw = max(14, int(round((W * scale) / 14)) * 14)
    hp, wp = nh // 14, nw // 14
    num_prefix = int(getattr(model, "num_prefix_tokens", 5))

    mean = torch.tensor([0.485, 0.456, 0.406], device=pred_hwc.device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=pred_hwc.device, dtype=torch.float32).view(1, 3, 1, 1)

    t_key = (target_hwc.data_ptr(), tuple(target_hwc.shape), nh, nw)
    if _DINOV2_CACHE["tgt_key"] != t_key:
        with torch.no_grad():
            t_in = F.interpolate(
                target_hwc.permute(2, 0, 1).unsqueeze(0),
                size=(nh, nw),
                mode="bilinear",
                align_corners=False,
            )
            t_norm = ((t_in - mean) / std).to(torch.bfloat16)
            t_tok = model.forward_features(t_norm)[:, num_prefix:, :].float()
            _DINOV2_CACHE["tgt_feats"] = F.normalize(t_tok, dim=-1).detach()
            _DINOV2_CACHE["tgt_key"] = t_key

    p_in = F.interpolate(
        pred_hwc.permute(2, 0, 1).unsqueeze(0),
        size=(nh, nw),
        mode="bilinear",
        align_corners=False,
    )
    p_norm = ((p_in - mean) / std).to(torch.bfloat16)
    p_tok = model.forward_features(p_norm)[:, num_prefix:, :].float()
    p_feats = F.normalize(p_tok, dim=-1)

    cos_sim = (p_feats * _DINOV2_CACHE["tgt_feats"]).sum(dim=-1)  # (1, hp*wp)
    per_patch = 1.0 - cos_sim
    if weight_map is not None:
        w_patch = F.adaptive_avg_pool2d(weight_map.view(1, 1, H, W), (hp, wp)).view(1, hp * wp)
        w_patch = w_patch / torch.clamp(w_patch.mean(), min=1e-6)
        return (per_patch * w_patch).mean()
    return per_patch.mean()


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
