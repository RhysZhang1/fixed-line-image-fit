import math
import torch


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
