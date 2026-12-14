from dataclasses import dataclass, field
from typing import Any
import torch


@dataclass
class PluginSpec:
    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Recipe:
    name: str
    width: float | None = 1.6
    alpha: float | None = 0.04
    num_lines: int | None = 20000
    bg_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    weight_map: PluginSpec = field(default_factory=lambda: PluginSpec("uniform"))
    background: PluginSpec = field(default_factory=lambda: PluginSpec("fixed"))
    config_resolver: PluginSpec = field(default_factory=lambda: PluginSpec("fixed"))
    initializer: PluginSpec = field(default_factory=lambda: PluginSpec("radon_batch_nms"))
    stopper: PluginSpec = field(default_factory=lambda: PluginSpec("fixed_n"))
    losses: list[PluginSpec] = field(
        default_factory=lambda: [
            PluginSpec("charb_mse", {"weight": 1.0}),
            PluginSpec("sobel_edge", {"weight": 0.25}),
        ]
    )
    refiners: list[PluginSpec] = field(default_factory=lambda: [PluginSpec("soft_joint")])


@dataclass
class PipelineContext:
    target: torch.Tensor
    init_canvas: torch.Tensor
    weight_map: torch.Tensor
    width: float
    alpha: float
    num_lines: int
    lines: torch.Tensor | None = None
    stage_times: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
