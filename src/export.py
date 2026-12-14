import json
import math
import os
import re
import subprocess
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from renderer import hard_render_lines, hard_render_lines_striped, scale_lines_to_resolution
from engine.geometry import canonicalize_lines


def load_image_long_edge(path: str, long_edge: int = 512, device: str = "cuda") -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if w >= h:
        new_w = long_edge
        new_h = max(1, int(round(h * long_edge / w)))
    else:
        new_h = long_edge
        new_w = max(1, int(round(w * long_edge / h)))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32).contiguous()


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device="cuda", dtype=torch.float32):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2d = (g[:, None] * g[None, :]).view(1, 1, window_size, window_size)
    return w2d.expand(3, 1, window_size, window_size).contiguous()


@torch.no_grad()
def compute_ssim(pred_hwc: torch.Tensor, target_hwc: torch.Tensor) -> float:
    p = pred_hwc.permute(2, 0, 1).unsqueeze(0)
    t = target_hwc.permute(2, 0, 1).unsqueeze(0)
    win = _gaussian_window(11, 1.5, device=p.device, dtype=p.dtype)
    pad = 5
    mu1 = F.conv2d(p, win, padding=pad, groups=3)
    mu2 = F.conv2d(t, win, padding=pad, groups=3)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(p * p, win, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(t * t, win, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(p * t, win, padding=pad, groups=3) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return float(ssim_map.mean().item())


@torch.no_grad()
def compute_weighted_ssim(
    pred_hwc: torch.Tensor,
    target_hwc: torch.Tensor,
    weight_map: torch.Tensor | None = None,
) -> float:
    """Compute Gaussian-window SSIM weighted by normalized weight_map."""
    if weight_map is None:
        return compute_ssim(pred_hwc, target_hwc)
    p = pred_hwc.permute(2, 0, 1).unsqueeze(0)
    t = target_hwc.permute(2, 0, 1).unsqueeze(0)
    win = _gaussian_window(11, 1.5, device=p.device, dtype=p.dtype)
    pad = 5
    mu1 = F.conv2d(p, win, padding=pad, groups=3)
    mu2 = F.conv2d(t, win, padding=pad, groups=3)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(p * p, win, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(t * t, win, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(p * t, win, padding=pad, groups=3) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    wn = (weight_map / torch.clamp(weight_map.mean(), min=1e-6)).view(1, 1, weight_map.shape[0], weight_map.shape[1])
    return float((ssim_map.mean(dim=1, keepdim=True) * wn).mean().item())


@torch.no_grad()
def compute_sobel_edge_l1(pred_hwc: torch.Tensor, target_hwc: torch.Tensor) -> float:
    p = pred_hwc.permute(2, 0, 1).unsqueeze(0)
    t = target_hwc.permute(2, 0, 1).unsqueeze(0)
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
    pgx, pgy = F.conv2d(p, kx, padding=1, groups=3), F.conv2d(p, ky, padding=1, groups=3)
    tgx, tgy = F.conv2d(t, kx, padding=1, groups=3), F.conv2d(t, ky, padding=1, groups=3)
    return float(((pgx - tgx).abs().mean() + (pgy - tgy).abs().mean()).item())


@torch.no_grad()
def compute_early_survival(H: int, W: int, lines: torch.Tensor, width: float, alpha: float) -> tuple[float, float]:
    """Measure mean pixel hit count and mean transmittance from line 0 to end."""
    device = lines.device
    xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) - 0.5 * W
    ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) - 0.5 * H
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    hits = torch.zeros((H, W), device=device, dtype=torch.int32)
    hw = 0.5 * width
    chunk = max(16, min(256, int(64 * 1024 * 1024 // max(H * W * 4, 1))))
    N = lines.shape[0]
    for start in range(0, N, chunk):
        sub = lines[start : start + chunk]
        rho = sub[:, 0].view(-1, 1, 1)
        cos_t = torch.cos(sub[:, 1]).view(-1, 1, 1)
        sin_t = torch.sin(sub[:, 1]).view(-1, 1, 1)
        s = xx.unsqueeze(0) * cos_t + yy.unsqueeze(0) * sin_t - rho
        hits += (s.abs() <= hw).sum(dim=0, dtype=torch.int32)
    transmittance = (1.0 - alpha) ** hits.float()
    return float(transmittance.mean().item()), float(hits.float().mean().item())


@torch.no_grad()
def evaluate_hard_metrics(
    target_hwc: torch.Tensor,
    init_canvas: torch.Tensor,
    lines: torch.Tensor,
    width: float,
    alpha: float,
) -> tuple[torch.Tensor, dict]:
    H, W, _ = target_hwc.shape
    canon = canonicalize_lines(lines)
    hard_img = hard_render_lines(init_canvas, canon, width=width, alpha=alpha)
    diff = hard_img - target_hwc
    mse = float((diff * diff).mean().item())
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    l1 = float(diff.abs().mean().item())
    ssim = compute_ssim(hard_img, target_hwc)
    edge_l1 = compute_sobel_edge_l1(hard_img, target_hwc)
    near_white = float((canon[:, 2:5].mean(dim=1) > 0.92).float().mean().item())
    early_surv, mean_hits = compute_early_survival(H, W, canon, width=width, alpha=alpha)
    return hard_img, {
        "psnr": psnr,
        "ssim": ssim,
        "l1": l1,
        "edge_l1": edge_l1,
        "near_white_ratio": near_white,
        "early_survival": early_surv,
        "mean_hits": mean_hits,
    }


@torch.no_grad()
def evaluate_metrics_with_weight(
    target_hwc: torch.Tensor,
    init_canvas: torch.Tensor,
    lines: torch.Tensor,
    width: float,
    alpha: float,
    weight_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Compute both full-image and focus-weighted strict hard-render metrics."""
    hard_img, metrics = evaluate_hard_metrics(target_hwc, init_canvas, lines, width=width, alpha=alpha)
    if weight_map is None:
        metrics["focus_psnr"] = metrics["psnr"]
        metrics["focus_ssim"] = metrics["ssim"]
        metrics["focus_l1"] = metrics["l1"]
        metrics["focus_edge_l1"] = metrics["edge_l1"]
        return hard_img, metrics

    wn = (weight_map / torch.clamp(weight_map.mean(), min=1e-6)).unsqueeze(-1)  # (H, W, 1)
    diff = hard_img - target_hwc
    f_mse = float(((diff * diff) * wn).mean().item())
    f_psnr = -10.0 * math.log10(max(f_mse, 1e-12))
    f_l1 = float((diff.abs() * wn).mean().item())

    p = hard_img.permute(2, 0, 1).unsqueeze(0)
    t = target_hwc.permute(2, 0, 1).unsqueeze(0)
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
    pgx, pgy = F.conv2d(p, kx, padding=1, groups=3), F.conv2d(p, ky, padding=1, groups=3)
    tgx, tgy = F.conv2d(t, kx, padding=1, groups=3), F.conv2d(t, ky, padding=1, groups=3)
    w_nchw = wn.permute(2, 0, 1).unsqueeze(0)
    f_edge_l1 = float((((pgx - tgx).abs() + (pgy - tgy).abs()) * w_nchw).mean().item())

    metrics["focus_psnr"] = f_psnr
    metrics["focus_ssim"] = compute_weighted_ssim(hard_img, target_hwc, weight_map)
    metrics["focus_l1"] = f_l1
    metrics["focus_edge_l1"] = f_edge_l1
    return hard_img, metrics


def tensor_to_pil(img_hwc: torch.Tensor) -> Image.Image:
    arr = (torch.clamp(img_hwc, 0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def save_png(path: str, img_hwc: torch.Tensor):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tensor_to_pil(img_hwc).save(path)


def save_lines_json(
    path: str,
    lines: torch.Tensor,
    width: int,
    height: int,
    line_width: float,
    alpha: float,
    bg_rgb: tuple[float, float, float],
    extra_meta: dict | None = None,
):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    canon = canonicalize_lines(lines).detach().cpu().tolist()
    payload = {
        "width": int(width),
        "height": int(height),
        "line_width": float(line_width),
        "alpha": float(alpha),
        "bg_rgb": [float(x) for x in bg_rgb],
        "num_lines": len(canon),
        "lines": [[float(v) for v in row] for row in canon],
    }
    if extra_meta:
        payload["meta"] = extra_meta
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def render_weight_map_overlay(target_hwc: torch.Tensor, wmap: torch.Tensor) -> torch.Tensor:
    """Blend normalized weight_map jet heatmap over target image for inspection."""
    mn = float(wmap.min().item())
    mx = float(wmap.max().item())
    v = (wmap - mn) / max(mx - mn, 1e-6)
    r = torch.clamp(1.5 - (4.0 * v - 3.0).abs(), 0.0, 1.0)
    g = torch.clamp(1.5 - (4.0 * v - 2.0).abs(), 0.0, 1.0)
    b = torch.clamp(1.5 - (4.0 * v - 1.0).abs(), 0.0, 1.0)
    heat = torch.stack([r, g, b], dim=-1)
    return torch.clamp(0.45 * target_hwc + 0.55 * heat, 0.0, 1.0)


def allocate_numbered_dir(parent_dir: str, prefix: str = "", digits: int = 3) -> str:
    """Allocate the next monotonic numbered subdirectory under parent_dir (e.g. 001, 002)."""
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    nums: list[int] = []
    if os.path.isdir(parent_dir):
        for entry in os.listdir(parent_dir):
            m = pat.match(entry)
            if m:
                nums.append(int(m.group(1)))
    next_idx = max(nums, default=0) + 1
    return os.path.join(parent_dir, f"{prefix}{next_idx:0{digits}d}")


def resolve_unique_dir(path: str, digits: int = 3, overwrite: bool = False) -> str:
    """Return path if empty/missing/overwrite, else next monotonically numbered sibling (<name>_001)."""
    norm = os.path.normpath(path)
    if overwrite or not os.path.exists(norm) or (os.path.isdir(norm) and not os.listdir(norm)):
        return norm
    parent = os.path.dirname(norm) or "."
    base = os.path.basename(norm)
    pat = re.compile(rf"^{re.escape(base)}_(\d+)$")
    nums = [int(m.group(1)) for entry in os.listdir(parent) if (m := pat.match(entry))]
    next_idx = max(nums, default=0) + 1
    return os.path.join(parent, f"{base}_{next_idx:0{digits}d}")


def resolve_unique_file(path: str, digits: int = 3, overwrite: bool = False) -> str:
    """Return path if missing/overwrite, else next monotonically numbered file (<stem>_001<ext>)."""
    if overwrite or not os.path.exists(path):
        return path
    parent = os.path.dirname(path) or "."
    stem, ext = os.path.splitext(os.path.basename(path))
    pat = re.compile(rf"^{re.escape(stem)}_(\d+){re.escape(ext)}$")
    nums = (
        [int(m.group(1)) for entry in os.listdir(parent) if (m := pat.match(entry))]
        if os.path.isdir(parent)
        else []
    )
    next_idx = max(nums, default=0) + 1
    return os.path.join(parent, f"{stem}_{next_idx:0{digits}d}{ext}")


def save_run_outputs(
    out_dir: str,
    result: dict,
    target_hwc: torch.Tensor | None = None,
    include_weight_map: bool = True,
    auto_number: bool = False,
) -> str:
    """Save result.png, full lines.json (with metadata), and optional weight_map.png. Never renders MP4."""
    if auto_number:
        out_dir = resolve_unique_dir(out_dir, overwrite=False)
    os.makedirs(out_dir, exist_ok=True)
    final_img = result["final_img"]
    H, W, _ = final_img.shape
    recipe = result["recipe"]
    save_png(os.path.join(out_dir, "result.png"), final_img)

    extra_meta = {
        "recipe": recipe.name,
        "weight_map": recipe.weight_map.name,
        "background": recipe.background.name,
        "config_resolver": recipe.config_resolver.name,
        "initializer": recipe.initializer.name,
        "stopper": recipe.stopper.name,
        "metrics": result["final_metrics"],
        "stage_times": result["stage_times"],
    }
    if result.get("bg_meta") and result["bg_meta"].get("mode") != "fixed":
        extra_meta["bg_meta"] = result["bg_meta"]
    if "resolver_meta" in result and result["resolver_meta"]:
        extra_meta["resolver_meta"] = result["resolver_meta"]

    bg_rgb_out = tuple(float(x) for x in result.get("bg_rgb", recipe.bg_rgb))
    save_lines_json(
        os.path.join(out_dir, "lines.json"),
        result["lines"],
        width=W,
        height=H,
        line_width=result["width"],
        alpha=result["alpha"],
        bg_rgb=bg_rgb_out,
        extra_meta=extra_meta,
    )

    if include_weight_map and result.get("weight_map") is not None:
        wmap = result["weight_map"]
        spread = float((wmap - wmap.mean()).abs().max().item())
        if spread > 1e-4:
            if target_hwc is not None:
                vis = render_weight_map_overlay(target_hwc, wmap)
            else:
                v = (wmap - wmap.min()) / max(float((wmap.max() - wmap.min()).item()), 1e-6)
                vis = v.unsqueeze(-1).expand(H, W, 3)
            save_png(os.path.join(out_dir, "weight_map.png"), vis)
    return out_dir


def _get_font(size: int = 16):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def make_comparison_grid(
    path: str,
    panels: list[tuple[str, torch.Tensor]],
    cols: int | None = None,
    pad: int = 12,
    header_h: int = 44,
):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    assert len(panels) > 0
    if cols is None:
        cols = len(panels)
    rows = (len(panels) + cols - 1) // cols

    sample_pil = tensor_to_pil(panels[0][1])
    pw, ph = sample_pil.size
    canvas_w = cols * pw + (cols + 1) * pad
    canvas_h = rows * (ph + header_h) + (rows + 1) * pad
    board = Image.new("RGB", (canvas_w, canvas_h), (242, 242, 245))
    draw = ImageDraw.Draw(board)
    font = _get_font(15)

    for idx, (label, img_t) in enumerate(panels):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (pw + pad)
        y0 = pad + r * (ph + header_h + pad)
        draw.rectangle([x0, y0, x0 + pw, y0 + header_h], fill=(32, 36, 44))
        lines_txt = label.split("\n")
        ty = y0 + 5
        for line_txt in lines_txt[:2]:
            draw.text((x0 + 8, ty), line_txt, fill=(245, 245, 250), font=font)
            ty += 18
        pil_img = tensor_to_pil(img_t)
        if pil_img.size != (pw, ph):
            pil_img = pil_img.resize((pw, ph), Image.Resampling.NEAREST)
        board.paste(pil_img, (x0, y0 + header_h))

    board.save(path)


@torch.no_grad()
def export_hires_from_lines(
    lines: torch.Tensor,
    src_w: int,
    src_h: int,
    src_line_width: float,
    alpha: float,
    bg_rgb: tuple[float, float, float],
    dst_w: int,
    dst_h: int,
    out_png_path: str,
    out_json_path: str | None = None,
    strip_h: int = 512,
    extra_meta: dict | None = None,
) -> dict:
    """Losslessly scale centered lines to (dst_w, dst_h) and striped-render to PNG (plus optional scaled JSON)."""
    parent = os.path.dirname(out_png_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    scaled_lines, dst_lw = scale_lines_to_resolution(lines, src_w, src_h, dst_w, dst_h, src_line_width)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    arr_u8 = hard_render_lines_striped(
        scaled_lines,
        H=int(dst_h),
        W=int(dst_w),
        width=float(dst_lw),
        alpha=float(alpha),
        bg_rgb=tuple(float(x) for x in bg_rgb),
        strip_h=int(strip_h),
    )
    torch.cuda.synchronize()
    render_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    Image.fromarray(arr_u8, mode="RGB").save(out_png_path)
    save_seconds = time.perf_counter() - t1

    if out_json_path is not None:
        meta = dict(extra_meta) if extra_meta else {}
        meta["scaled_from"] = {"width": int(src_w), "height": int(src_h), "line_width": float(src_line_width)}
        save_lines_json(
            out_json_path,
            scaled_lines,
            width=int(dst_w),
            height=int(dst_h),
            line_width=float(dst_lw),
            alpha=float(alpha),
            bg_rgb=tuple(float(x) for x in bg_rgb),
            extra_meta=meta,
        )

    return {
        "src_w": int(src_w),
        "src_h": int(src_h),
        "dst_w": int(dst_w),
        "dst_h": int(dst_h),
        "dst_line_width": float(dst_lw),
        "num_lines": int(scaled_lines.shape[0]),
        "render_seconds": float(render_seconds),
        "save_seconds": float(save_seconds),
    }


@torch.no_grad()
def export_hires_from_json(
    json_path: str,
    out_png_path: str,
    dst_w: int | None = None,
    dst_h: int | None = None,
    ref_image: str | None = None,
    scale: float | None = None,
    out_json_path: str | None = None,
    strip_h: int = 512,
) -> dict:
    """Load lines.json, resolve target dimensions, and export lossless striped hard-cutoff PNG."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    src_w = int(data["width"])
    src_h = int(data["height"])
    src_lw = float(data["line_width"])
    alpha = float(data["alpha"])
    bg_rgb = tuple(float(x) for x in data["bg_rgb"])
    lines = torch.tensor(data["lines"], device="cuda", dtype=torch.float32)

    if ref_image is not None:
        with Image.open(ref_image) as im:
            dst_w, dst_h = im.size
    elif scale is not None:
        dst_w = max(1, int(round(src_w * float(scale))))
        dst_h = max(1, int(round(src_h * float(scale))))
    elif dst_w is not None and dst_h is None:
        dst_h = max(1, int(round(src_h * (float(dst_w) / src_w))))
    elif dst_h is not None and dst_w is None:
        dst_w = max(1, int(round(src_w * (float(dst_h) / src_h))))
    elif dst_w is None and dst_h is None:
        dst_w, dst_h = src_w, src_h

    return export_hires_from_lines(
        lines=lines,
        src_w=src_w,
        src_h=src_h,
        src_line_width=src_lw,
        alpha=alpha,
        bg_rgb=bg_rgb,
        dst_w=int(dst_w),
        dst_h=int(dst_h),
        out_png_path=out_png_path,
        out_json_path=out_json_path,
        strip_h=strip_h,
        extra_meta=data.get("meta"),
    )


@torch.no_grad()
def render_replay_mp4(json_path: str, mp4_path: str, num_frames: int = 120, fps: int = 30):
    parent = os.path.dirname(mp4_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    W = int(data["width"])
    H = int(data["height"])
    lw = float(data["line_width"])
    alpha = float(data["alpha"])
    bg_rgb = data["bg_rgb"]
    lines = torch.tensor(data["lines"], device="cuda", dtype=torch.float32)
    N = lines.shape[0]

    # H.264 yuv420p requires even width and height
    W_even = W + (W % 2)
    H_even = H + (H % 2)
    bg_u8 = np.clip(np.array(bg_rgb, dtype=np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)

    cmd = [
        "/usr/bin/ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W_even}x{H_even}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-movflags", "+faststart",
        mp4_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    bg = torch.tensor(bg_rgb, device="cuda", dtype=torch.float32).view(1, 1, 3).expand(H, W, 3).contiguous()
    cur_canvas = bg.clone()
    counts = np.unique(np.linspace(0, N, num_frames, dtype=np.int64))
    prev = 0
    for cnt in counts:
        if cnt > prev:
            cur_canvas = hard_render_lines(cur_canvas, lines[prev:cnt], width=lw, alpha=alpha)
            prev = int(cnt)
        arr = (torch.clamp(cur_canvas, 0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        if W_even != W or H_even != H:
            padded = np.empty((H_even, W_even, 3), dtype=np.uint8)
            padded[:, :] = bg_u8
            padded[:H, :W] = arr
            arr = padded
        proc.stdin.write(arr.tobytes())

    # Hold final frame for 1 second
    for _ in range(fps):
        proc.stdin.write(arr.tobytes())

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"ffmpeg failed ({ret}): {err}")
