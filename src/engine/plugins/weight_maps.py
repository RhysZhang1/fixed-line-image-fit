import contextlib
import gc
import os
import math
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

from engine.registry import register_weight_map


def _gaussian_blur_2d(x_hw: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return x_hw
    radius = max(1, int(math.ceil(2.5 * sigma)))
    ksize = 2 * radius + 1
    coords = torch.arange(ksize, device=x_hw.device, dtype=torch.float32) - radius
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kx = g.view(1, 1, 1, ksize)
    ky = g.view(1, 1, ksize, 1)
    inp = x_hw.unsqueeze(0).unsqueeze(0)
    inp = F.pad(inp, (radius, radius, 0, 0), mode="replicate")
    inp = F.conv2d(inp, kx)
    inp = F.pad(inp, (0, 0, radius, radius), mode="replicate")
    inp = F.conv2d(inp, ky)
    return inp[0, 0]


def _robust_norm01(x: torch.Tensor, q_low: float = 0.15, q_high: float = 0.92) -> torch.Tensor:
    flat = x.reshape(-1)
    lo = torch.quantile(flat, q_low)
    hi = torch.quantile(flat, q_high)
    if (hi - lo) < 1e-6:
        return torch.zeros_like(x)
    return torch.clamp((x - lo) / (hi - lo), 0.0, 1.0)


def _compute_detail_energy(target_hwc: torch.Tensor) -> torch.Tensor:
    p = target_hwc.permute(2, 0, 1).unsqueeze(0)
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=p.device,
        dtype=p.dtype,
    ).view(1, 1, 3, 3).expand(3, 1, 3, 3) / 4.0
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=p.device,
        dtype=p.dtype,
    ).view(1, 1, 3, 3).expand(3, 1, 3, 3) / 4.0

    gx1, gy1 = F.conv2d(p, kx, padding=1, groups=3), F.conv2d(p, ky, padding=1, groups=3)
    e1 = torch.sqrt(gx1 * gx1 + gy1 * gy1 + 1e-8).mean(dim=1)[0]

    p2 = F.avg_pool2d(p, kernel_size=2, stride=2, ceil_mode=True)
    gx2, gy2 = F.conv2d(p2, kx, padding=1, groups=3), F.conv2d(p2, ky, padding=1, groups=3)
    e2_small = torch.sqrt(gx2 * gx2 + gy2 * gy2 + 1e-8).mean(dim=1, keepdim=True)
    e2 = F.interpolate(e2_small, size=e1.shape, mode="bilinear", align_corners=False)[0, 0]

    raw = 0.65 * e1 + 0.35 * e2
    smooth = _gaussian_blur_2d(raw, sigma=4.0)
    p95 = torch.quantile(smooth.reshape(-1), 0.95).clamp_min(1e-6)
    return torch.clamp(smooth / p95, 0.0, 1.0)


def _compose_weight_map(
    fg_prob_hw: torch.Tensor,
    target_hwc: torch.Tensor,
    w_min: float = 0.25,
    w_max: float = 3.5,
    detail_boost: float = 0.6,
    border_fade: bool = True,
    flat_floor: float = 0.0,
) -> torch.Tensor:
    H, W, _ = target_hwc.shape
    fg = torch.clamp(fg_prob_hw, 0.0, 1.0)
    detail = _compute_detail_energy(target_hwc)
    raw = fg * (1.0 + detail_boost * detail)

    if border_fade:
        margin_h = max(2, int(round(0.02 * H)))
        margin_w = max(2, int(round(0.02 * W)))
        ys = torch.arange(H, device=fg.device, dtype=torch.float32)
        xs = torch.arange(W, device=fg.device, dtype=torch.float32)
        dy = torch.minimum(ys, (H - 1) - ys) / float(margin_h)
        dx = torch.minimum(xs, (W - 1) - xs) / float(margin_w)
        fade = 0.75 + 0.25 * torch.clamp(torch.minimum(dy[:, None], dx[None, :]), 0.0, 1.0)
        raw = raw * fade

    lo = torch.quantile(raw.reshape(-1), 0.05)
    hi = torch.quantile(raw.reshape(-1), 0.98)
    if (hi - lo) < 1e-6:
        return torch.ones((H, W), device=fg.device, dtype=torch.float32)
    normed = torch.clamp((raw - lo) / (hi - lo), 0.0, 1.0)
    out_w = w_min + (w_max - w_min) * normed

    if flat_floor > w_min:
        mean_rgb = torch.stack([_gaussian_blur_2d(target_hwc[..., c], sigma=3.5) for c in range(3)], dim=-1)
        var_hw = _gaussian_blur_2d(((target_hwc - mean_rgb) ** 2).mean(dim=-1), sigma=3.5)
        std_hw = torch.sqrt(var_hw + 1e-8)
        flat_mask = torch.exp(-((std_hw / 0.032) ** 2)) * torch.exp(-((detail / 0.12) ** 2))
        out_w = torch.maximum(out_w, float(flat_floor) * flat_mask)

    return out_w.contiguous()


def _semantic_fg_from_patches(
    feats_hwd: torch.Tensor,
    target_hw: tuple[int, int],
    cls_attn_hw: torch.Tensor | None = None,
) -> torch.Tensor:
    hp, wp, D = feats_hwd.shape
    feats = F.normalize(feats_hwd.float(), dim=-1)

    # Collect 4 border strips
    top = feats[0, :, :]
    bot = feats[hp - 1, :, :]
    left = feats[1 : hp - 1, 0, :] if hp > 2 else feats[:, 0, :]
    right = feats[1 : hp - 1, wp - 1, :] if hp > 2 else feats[:, wp - 1, :]
    border = torch.cat([top, bot, left, right], dim=0)  # (M, D)

    flat = feats.reshape(hp * wp, D)
    sims = flat @ border.T  # (P, M)
    k_top = max(1, int(math.ceil(0.15 * border.shape[0])))
    topk_sim = torch.topk(sims, k=k_top, dim=1).values.mean(dim=1)
    fg_border = _robust_norm01((1.0 - topk_sim).view(hp, wp), 0.15, 0.92)

    # 1D deterministic SVD leading component oriented by border vs interior
    centered = flat - flat.mean(dim=0, keepdim=True)
    u, _, _ = torch.linalg.svd(centered, full_matrices=False)
    pca_map = u[:, 0].view(hp, wp)
    border_mask = torch.zeros((hp, wp), device=feats.device, dtype=torch.bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True
    if pca_map[border_mask].mean() > pca_map[~border_mask].mean():
        pca_map = -pca_map
    fg_pca = _robust_norm01(pca_map, 0.15, 0.92)

    if cls_attn_hw is not None:
        fg_attn = _robust_norm01(cls_attn_hw.float(), 0.15, 0.95)
        fg_low = 0.45 * fg_attn + 0.35 * fg_border + 0.20 * fg_pca
    else:
        fg_low = 0.60 * fg_border + 0.40 * fg_pca

    fg_up = F.interpolate(
        fg_low.unsqueeze(0).unsqueeze(0),
        size=target_hw,
        mode="bicubic",
        align_corners=False,
    )[0, 0]
    fg_smooth = _gaussian_blur_2d(torch.clamp(fg_up, 0.0, 1.0), sigma=5.0)
    return torch.clamp(fg_smooth, 0.0, 1.0)


def _resize_to_multiple(
    target_hwc: torch.Tensor,
    long_edge: int,
    mult: int,
) -> tuple[torch.Tensor, int, int]:
    H, W, _ = target_hwc.shape
    scale = long_edge / max(H, W)
    nh = max(mult, int(round((H * scale) / mult)) * mult)
    nw = max(mult, int(round((W * scale) / mult)) * mult)
    p = target_hwc.permute(2, 0, 1).unsqueeze(0)
    resized = F.interpolate(p, size=(nh, nw), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    return resized, nh, nw


_CACHE_MODELS = False
_MODEL_CACHE: dict[tuple[str, str, str], object] = {}


def clear_weight_map_model_cache():
    """Release any cached vision backbones held for batch processing."""
    if not _MODEL_CACHE:
        return
    objs = list(_MODEL_CACHE.values())
    _MODEL_CACHE.clear()
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _model_on_device(model) -> torch.device | None:
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return None


def _move_cached_models(device: str | torch.device) -> int:
    if not _MODEL_CACHE:
        return 0
    target_dev = torch.device(device)
    moved = 0
    for model in _MODEL_CACHE.values():
        cur_dev = _model_on_device(model)
        if cur_dev != target_dev and hasattr(model, "to"):
            model.to(target_dev)
            moved += 1
    return moved


def offload_weight_map_model_cache() -> int:
    """Move all cached weight-map models from GPU to CPU RAM."""
    return _move_cached_models("cpu")


def restore_weight_map_model_cache(device: str | torch.device = "cuda") -> int:
    """Move all cached weight-map models back to the target CUDA device."""
    return _move_cached_models(device)


@contextlib.contextmanager
def weight_map_model_cache(enabled: bool = True):
    """Context manager to reuse loaded vision backbones across batch runs and free them on exit."""
    global _CACHE_MODELS
    prev = _CACHE_MODELS
    _CACHE_MODELS = bool(enabled)
    try:
        yield
    finally:
        _CACHE_MODELS = prev
        if not prev:
            clear_weight_map_model_cache()


def _free_model(*objs):
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


@register_weight_map("uniform")
def uniform_weight_map(target: torch.Tensor, **kwargs) -> torch.Tensor:
    """Uniform 1.0 weight across all pixels."""
    H, W, _ = target.shape
    return torch.ones((H, W), device=target.device, dtype=torch.float32)


@register_weight_map("focus_cv")
@torch.no_grad()
def focus_cv_weight_map(
    target: torch.Tensor,
    w_min: float = 0.25,
    w_max: float = 3.5,
    detail_boost: float = 0.6,
    flat_floor: float = 0.0,
    **kwargs,
) -> torch.Tensor:
    """Pure CV subject saliency: border K-means palette + geodesic connectivity + Sobel detail."""
    H, W, _ = target.shape
    scale = 128.0 / max(H, W)
    hs = max(16, int(round(H * scale)))
    ws = max(16, int(round(W * scale)))
    small = F.interpolate(
        target.permute(2, 0, 1).unsqueeze(0),
        size=(hs, ws),
        mode="bilinear",
        align_corners=False,
    )[0].permute(1, 2, 0)  # (hs, ws, 3)

    # 4-border pixels for background palette
    border_pts = torch.cat(
        [
            small[0, :, :],
            small[hs - 1, :, :],
            small[1 : hs - 1, 0, :],
            small[1 : hs - 1, ws - 1, :],
        ],
        dim=0,
    )
    K = min(6, border_pts.shape[0])
    idx0 = torch.linspace(0, border_pts.shape[0] - 1, K, device=target.device).long()
    centers = border_pts[idx0].clone()
    for _ in range(10):
        dists = torch.cdist(border_pts, centers)
        assign = dists.argmin(dim=1)
        for k in range(K):
            mask = assign == k
            if mask.any():
                centers[k] = border_pts[mask].mean(dim=0)

    # Pixel color distance to nearest border palette color
    flat_s = small.reshape(-1, 3)
    color_dist = torch.cdist(flat_s, centers).min(dim=1).values.view(hs, ws)

    # Soft geodesic connectivity from the 4 borders
    bg_seed = torch.zeros((hs, ws), device=target.device, dtype=torch.float32)
    bg_seed[0, :] = 1.0
    bg_seed[-1, :] = 1.0
    bg_seed[:, 0] = 1.0
    bg_seed[:, -1] = 1.0

    # Local color affinity for 4-neighbor propagation
    pad_s = F.pad(small.permute(2, 0, 1).unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0].permute(1, 2, 0)
    sigma_c = 0.14
    aff_u = torch.exp(-((small - pad_s[0:hs, 1 : ws + 1]) ** 2).sum(dim=-1) / (2 * sigma_c ** 2))
    aff_d = torch.exp(-((small - pad_s[2 : hs + 2, 1 : ws + 1]) ** 2).sum(dim=-1) / (2 * sigma_c ** 2))
    aff_l = torch.exp(-((small - pad_s[1 : hs + 1, 0:ws]) ** 2).sum(dim=-1) / (2 * sigma_c ** 2))
    aff_r = torch.exp(-((small - pad_s[1 : hs + 1, 2 : ws + 2]) ** 2).sum(dim=-1) / (2 * sigma_c ** 2))

    bg_conn = bg_seed.clone()
    for _ in range(12):
        pad_b = F.pad(bg_conn.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=1.0)[0, 0]
        prop = torch.maximum(
            torch.maximum(aff_u * pad_b[0:hs, 1 : ws + 1], aff_d * pad_b[2 : hs + 2, 1 : ws + 1]),
            torch.maximum(aff_l * pad_b[1 : hs + 1, 0:ws], aff_r * pad_b[1 : hs + 1, 2 : ws + 2]),
        )
        bg_conn = torch.maximum(bg_seed, prop * 0.96)

    fg_geo = _robust_norm01(1.0 - bg_conn, 0.10, 0.92)
    fg_col = _robust_norm01(color_dist, 0.15, 0.92)

    ys = torch.linspace(-1.0, 1.0, hs, device=target.device)
    xs = torch.linspace(-1.0, 1.0, ws, device=target.device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    center_prior = torch.exp(-(xx * xx + yy * yy) / 0.85)

    fg_low = 0.50 * fg_geo + 0.35 * fg_col + 0.15 * center_prior
    fg_up = F.interpolate(fg_low.unsqueeze(0).unsqueeze(0), size=(H, W), mode="bicubic", align_corners=False)[0, 0]
    fg_smooth = _gaussian_blur_2d(torch.clamp(fg_up, 0.0, 1.0), sigma=5.0)
    return _compose_weight_map(
        fg_smooth, target, w_min=w_min, w_max=w_max, detail_boost=detail_boost, flat_floor=flat_floor
    )


@register_weight_map("dinov3_focus")
@torch.no_grad()
def dinov3_focus_weight_map(
    target: torch.Tensor,
    model_dir: str = "models/DINOv3",
    long_edge: int = 512,
    w_min: float = 0.25,
    w_max: float = 3.5,
    detail_boost: float = 0.6,
    flat_floor: float = 0.0,
    **kwargs,
) -> torch.Tensor:
    """Subject weight map from local DINOv3 ViT-L/16 + RoPE + 4 register tokens."""
    from transformers import AutoModel

    H, W, _ = target.shape
    x, nh, nw = _resize_to_multiple(target, long_edge=long_edge, mult=16)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    x_norm = ((x - mean) / std).to(torch.bfloat16)

    cache_key = ("dinov3_focus", model_dir, str(target.device))
    model = _MODEL_CACHE.get(cache_key) if _CACHE_MODELS else None
    if model is None:
        model = AutoModel.from_pretrained(model_dir, dtype=torch.bfloat16, local_files_only=True).to(target.device).eval()
        if _CACHE_MODELS:
            _MODEL_CACHE[cache_key] = model
    elif _model_on_device(model) != target.device:
        model.to(target.device)

    num_reg = int(getattr(model.config, "num_register_tokens", 4))
    out = model(pixel_values=x_norm)
    patch_tokens = out.last_hidden_state[0, 1 + num_reg :, :]
    hp, wp = nh // 16, nw // 16
    feats_hwd = patch_tokens.view(hp, wp, -1).detach().float()

    if _CACHE_MODELS:
        _free_model(out, x_norm)
    else:
        _free_model(model, out, x_norm)
    fg = _semantic_fg_from_patches(feats_hwd, target_hw=(H, W))
    return _compose_weight_map(
        fg, target, w_min=w_min, w_max=w_max, detail_boost=detail_boost, flat_floor=flat_floor
    )


@register_weight_map("dinov3_clean_bg")
@torch.no_grad()
def dinov3_clean_bg_weight_map(target: torch.Tensor, flat_floor: float = 0.95, **kwargs) -> torch.Tensor:
    """DINOv3 subject focus + flat background guard to prevent dark line bleeding on clean areas."""
    return dinov3_focus_weight_map(target, flat_floor=flat_floor, **kwargs)


@register_weight_map("radio_focus")
@torch.no_grad()
def radio_focus_weight_map(
    target: torch.Tensor,
    model_dir: str = "models/RADIO/C-RADIOv4-SO400M",
    long_edge: int = 512,
    w_min: float = 0.25,
    w_max: float = 3.5,
    detail_boost: float = 0.6,
    flat_floor: float = 0.0,
    **kwargs,
) -> torch.Tensor:
    """Subject weight map from local C-RADIOv4-SO400M (SAM+DINO+CLIP distilled)."""
    from transformers import AutoModel

    H, W, _ = target.shape
    cache_key = ("radio_focus", model_dir, str(target.device))
    model = _MODEL_CACHE.get(cache_key) if _CACHE_MODELS else None
    if model is None:
        model = (
            AutoModel.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.bfloat16, local_files_only=True)
            .to(target.device)
            .eval()
        )
        if _CACHE_MODELS:
            _MODEL_CACHE[cache_key] = model
    elif _model_on_device(model) != target.device:
        model.to(target.device)
    scale = long_edge / max(H, W)
    req_h = max(16, int(round(H * scale)))
    req_w = max(16, int(round(W * scale)))
    res = model.get_nearest_supported_resolution(req_h, req_w)
    nh, nw = int(res.height), int(res.width)
    patch_size = int(getattr(model.config, "patch_size", 16) or 16)

    x = F.interpolate(
        target.permute(2, 0, 1).unsqueeze(0),
        size=(nh, nw),
        mode="bicubic",
        align_corners=False,
    ).clamp(0.0, 1.0).to(torch.bfloat16)

    _, spatial = model(x)
    hp, wp = nh // patch_size, nw // patch_size
    if spatial.shape[1] != hp * wp:
        # Infer grid size keeping aspect ratio if patch_size differs
        hp = max(1, int(round(math.sqrt(spatial.shape[1] * nh / nw))))
        wp = max(1, spatial.shape[1] // hp)
    feats_hwd = spatial[0].view(hp, wp, -1).detach().float()

    if _CACHE_MODELS:
        _free_model(spatial, x)
    else:
        _free_model(model, spatial, x)
    fg = _semantic_fg_from_patches(feats_hwd, target_hw=(H, W))
    return _compose_weight_map(
        fg, target, w_min=w_min, w_max=w_max, detail_boost=detail_boost, flat_floor=flat_floor
    )


@register_weight_map("dino_b8_focus")
@torch.no_grad()
def dino_b8_focus_weight_map(
    target: torch.Tensor,
    ckpt_path: str = "models/DINO/dino_vitbase8_pretrain.pth",
    long_edge: int = 512,
    w_min: float = 0.25,
    w_max: float = 3.5,
    detail_boost: float = 0.6,
    flat_floor: float = 0.0,
    **kwargs,
) -> torch.Tensor:
    """Subject weight map from local DINOv1 ViT-B/8 (patch=8 high-res CLS attention + features)."""
    import timm

    H, W, _ = target.shape
    x, nh, nw = _resize_to_multiple(target, long_edge=long_edge, mult=8)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    x_norm = ((x - mean) / std).to(torch.bfloat16)

    cache_key = ("dino_b8_focus", ckpt_path, str(target.device))
    model = _MODEL_CACHE.get(cache_key) if _CACHE_MODELS else None
    if model is None:
        model = timm.create_model("vit_base_patch8_224.dino", pretrained=False, dynamic_img_size=True)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(sd, strict=True)
        model = model.to(device=target.device, dtype=torch.bfloat16).eval()
        if _CACHE_MODELS:
            _MODEL_CACHE[cache_key] = model
    elif _model_on_device(model) != target.device:
        model.to(target.device)

    qkv_cache = {}
    last_attn = model.blocks[-1].attn

    def _qkv_hook(mod, inp, out):
        qkv_cache["qkv"] = out.detach()

    handle = last_attn.qkv.register_forward_hook(_qkv_hook)
    feats = model.forward_features(x_norm)
    handle.remove()

    hp, wp = nh // 8, nw // 8
    qkv = qkv_cache["qkv"]  # (1, 1+P, 3*D)
    num_heads = last_attn.num_heads
    head_dim = qkv.shape[-1] // (3 * num_heads)
    qkv = qkv.view(1, qkv.shape[1], 3, num_heads, head_dim)
    q_cls = qkv[0, 0, 0, :, :].float()  # (H_attn, d)
    k_patch = qkv[0, 1:, 1, :, :].float()  # (P, H_attn, d)
    logits = torch.einsum("hd,phd->hp", q_cls, k_patch) * (head_dim ** -0.5)
    cls_attn = torch.softmax(logits, dim=-1).mean(dim=0).view(hp, wp)

    feats_hwd = feats[0, 1:, :].view(hp, wp, -1).detach().float()

    if _CACHE_MODELS:
        _free_model(feats, qkv_cache, x_norm)
    else:
        _free_model(model, feats, qkv_cache, x_norm)
    fg = _semantic_fg_from_patches(feats_hwd, target_hw=(H, W), cls_attn_hw=cls_attn)
    return _compose_weight_map(
        fg, target, w_min=w_min, w_max=w_max, detail_boost=detail_boost, flat_floor=flat_floor
    )


@register_weight_map("custom_mask")
@torch.no_grad()
def custom_mask_weight_map(
    target: torch.Tensor,
    mask_path: str,
    w_min: float = 0.25,
    w_max: float = 3.5,
    **kwargs,
) -> torch.Tensor:
    """Load an external grayscale weight mask image and map [0, 1] -> [w_min, w_max]."""
    H, W, _ = target.shape
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Custom mask not found: {mask_path}")
    img = Image.open(mask_path).convert("L").resize((W, H), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    m = torch.from_numpy(arr).to(device=target.device, dtype=torch.float32)
    return (w_min + (w_max - w_min) * torch.clamp(m, 0.0, 1.0)).contiguous()
