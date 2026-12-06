import torch
from engine.registry import register_weight_map


@register_weight_map("uniform")
def uniform_weight_map(target: torch.Tensor, **kwargs) -> torch.Tensor:
    """Uniform 1.0 weight across all pixels."""
    H, W, _ = target.shape
    return torch.ones((H, W), device=target.device, dtype=torch.float32)
