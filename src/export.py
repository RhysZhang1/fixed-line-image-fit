import json
import math
import os
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from renderer import hard_render_lines
from optimize import canonicalize_lines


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
    chunk = 256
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
    os.makedirs(os.path.dirname(path), exist_ok=True)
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
    os.makedirs(os.path.dirname(path), exist_ok=True)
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


def save_run_outputs(
    out_dir: str,
    result: dict,
    target_hwc: torch.Tensor | None = None,
    include_weight_map: bool = True,
):
    """Save result.png, full lines.json (with metadata), and optional weight_map.png. Never renders MP4."""
    os.makedirs(out_dir, exist_ok=True)
    final_img = result["final_img"]
    H, W, _ = final_img.shape
    recipe = result["recipe"]
    save_png(os.path.join(out_dir, "result.png"), final_img)

    extra_meta = {
        "recipe": recipe.name,
        "weight_map": recipe.weight_map.name,
        "config_resolver": recipe.config_resolver.name,
        "initializer": recipe.initializer.name,
        "stopper": recipe.stopper.name,
        "metrics": result["final_metrics"],
        "stage_times": result["stage_times"],
    }
    if "resolver_meta" in result and result["resolver_meta"]:
        extra_meta["resolver_meta"] = result["resolver_meta"]

    save_lines_json(
        os.path.join(out_dir, "lines.json"),
        result["lines"],
        width=W,
        height=H,
        line_width=result["width"],
        alpha=result["alpha"],
        bg_rgb=recipe.bg_rgb,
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
    os.makedirs(os.path.dirname(path), exist_ok=True)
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
def render_replay_mp4(json_path: str, mp4_path: str, num_frames: int = 120, fps: int = 30):
    os.makedirs(os.path.dirname(mp4_path), exist_ok=True)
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
            padded = np.full((H_even, W_even, 3), 255, dtype=np.uint8)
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
