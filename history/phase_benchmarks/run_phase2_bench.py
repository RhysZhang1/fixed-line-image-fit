import os
import sys

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch
from engine import PluginSpec, Recipe, run_ablation
from engine.plugins.losses import oklab_color_loss


def test_oklab_gradients():
    print("=== Testing OKLab Loss Gradients at Boundary Values ===")
    dev = torch.device("cuda")
    tgt = torch.rand((32, 32, 3), device=dev, dtype=torch.float32)
    for name, val_fn in [
        ("zeros", lambda: torch.zeros((32, 32, 3), device=dev, dtype=torch.float32)),
        ("ones", lambda: torch.ones((32, 32, 3), device=dev, dtype=torch.float32)),
        ("random", lambda: torch.rand((32, 32, 3), device=dev, dtype=torch.float32)),
    ]:
        p = val_fn().requires_grad_(True)
        loss = oklab_color_loss(p, tgt)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(p.grad).all(), f"Non-finite OKLab grad on {name}"
        print(f"  [PASS] oklab_color ({name}): loss={loss.item():.4f}, grad_norm={p.grad.norm().item():.4f}")


def make_ablation1_recipes(width: float = 1.6, alpha: float = 0.04, num_lines: int = 20000) -> list[Recipe]:
    std_losses = [
        PluginSpec("charb_mse", {"weight": 1.0}),
        PluginSpec("sobel_edge", {"weight": 0.25}),
    ]
    oklab_losses = [
        PluginSpec("charb_mse", {"weight": 1.0}),
        PluginSpec("sobel_edge", {"weight": 0.25}),
        PluginSpec("oklab_color", {"weight": 0.5}),
    ]
    return [
        Recipe(
            name="P2_0_base",
            width=width,
            alpha=alpha,
            num_lines=num_lines,
            weight_map=PluginSpec("uniform"),
            initializer=PluginSpec("radon_batch_nms", {"log_every": 5000}),
            losses=std_losses,
            refiners=[PluginSpec("soft_joint", {"steps": 400, "eval_every": 100})],
        ),
        Recipe(
            name="P2_1_fast_hc",
            width=width,
            alpha=alpha,
            num_lines=num_lines,
            weight_map=PluginSpec("uniform"),
            initializer=PluginSpec("radon_batch_nms", {"log_every": 5000}),
            losses=std_losses,
            refiners=[
                PluginSpec("soft_joint", {"steps": 180, "eval_every": 90}),
                PluginSpec("hard_color", {"steps": 150, "eval_every": 50}),
            ],
        ),
        Recipe(
            name="P2_2_reseed",
            width=width,
            alpha=alpha,
            num_lines=num_lines,
            weight_map=PluginSpec("uniform"),
            initializer=PluginSpec("radon_batch_nms", {"log_every": 5000}),
            losses=std_losses,
            refiners=[
                PluginSpec("soft_joint", {"steps": 180, "eval_every": 90}),
                PluginSpec("dead_line_reseed", {"prune_ratio": 0.10}),
                PluginSpec("soft_joint", {"steps": 120, "eval_every": 60, "lr_geom": 0.001, "lr_rgb": 0.025}),
                PluginSpec("hard_color", {"steps": 150, "eval_every": 50}),
            ],
        ),
        Recipe(
            name="P2_3_oklab",
            width=width,
            alpha=alpha,
            num_lines=num_lines,
            weight_map=PluginSpec("uniform"),
            initializer=PluginSpec("radon_batch_nms", {"log_every": 5000}),
            losses=oklab_losses,
            refiners=[
                PluginSpec("soft_joint", {"steps": 180, "eval_every": 90}),
                PluginSpec("dead_line_reseed", {"prune_ratio": 0.10}),
                PluginSpec("soft_joint", {"steps": 120, "eval_every": 60, "lr_geom": 0.001, "lr_rgb": 0.025}),
                PluginSpec("hard_color", {"steps": 150, "eval_every": 50}),
            ],
        ),
    ]


def main():
    test_oklab_gradients()

    print("\n==================== Ablation 1: w=1.6, a=0.04, N=20000 ====================")
    run_ablation(
        "example/流萤.jpg",
        make_ablation1_recipes(1.6, 0.04, 20000),
        out_grid_path="outputs/phase2_流萤.png",
        long_edge=512,
        verify_init_canvas=True,
    )
    run_ablation(
        "example/芙宁娜.jpg",
        make_ablation1_recipes(1.6, 0.04, 20000),
        out_grid_path="outputs/phase2_芙宁娜.png",
        long_edge=512,
        verify_init_canvas=True,
    )

    print("\n==================== Ablation 2 (1px Thin-Line): 流萤 w=1.0, a=0.03, N=30000 ====================")
    thin_recipes = make_ablation1_recipes(1.0, 0.03, 30000)[:3]
    run_ablation(
        "example/流萤.jpg",
        thin_recipes,
        out_grid_path="outputs/phase2_流萤_1px.png",
        long_edge=512,
        verify_init_canvas=True,
    )


if __name__ == "__main__":
    main()
