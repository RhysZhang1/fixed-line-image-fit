import json
import os
import sys

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from engine.ablation import run_ablation
from engine.pipeline import run_recipe
from engine.types import PluginSpec, Recipe
from export import load_image_long_edge
from renderer import hard_render_lines


P2_CHAMPION_REFINERS = [
    PluginSpec("soft_joint", {"steps": 180, "eval_every": 90}),
    PluginSpec("dead_line_reseed", {"prune_ratio": 0.10}),
    PluginSpec("soft_joint", {"steps": 120, "eval_every": 60, "lr_geom": 0.001, "lr_rgb": 0.025}),
    PluginSpec("hard_color", {"steps": 150, "eval_every": 50}),
]

BASE_LOSSES = [
    PluginSpec("charb_mse", {"weight": 1.0}),
    PluginSpec("sobel_edge", {"weight": 0.25}),
]


def make_phase4_recipe(
    name: str,
    width: float | None,
    alpha: float | None,
    num_lines: int | None,
) -> Recipe:
    return Recipe(
        name=name,
        width=width,
        alpha=alpha,
        num_lines=num_lines,
        weight_map=PluginSpec("dinov3_focus"),
        config_resolver=PluginSpec("optical_auto"),
        initializer=PluginSpec("radon_batch_nms"),
        stopper=PluginSpec("auto"),
        losses=BASE_LOSSES,
        refiners=P2_CHAMPION_REFINERS,
    )


def verify_n_locked_and_json_roundtrip():
    print("=== Unit Test: N-locked (w=None, alpha=None, N=12000) + lines.json roundtrip ===")
    target = load_image_long_edge("example/流萤.jpg", long_edge=512, device="cuda")
    rec = make_phase4_recipe("Unit_N12000_locked", width=None, alpha=None, num_lines=12000)
    out_dir = "outputs/phase4/_unit_n_locked"
    res = run_recipe(target, rec, verify_init_canvas=True, out_dir=out_dir)

    assert res["num_lines"] == 12000, f"Expected strictly 12000 lines, got {res['num_lines']}"
    json_path = os.path.join(out_dir, "lines.json")
    assert os.path.exists(json_path) and os.path.exists(os.path.join(out_dir, "result.png"))
    assert os.path.exists(os.path.join(out_dir, "weight_map.png"))

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["num_lines"] == 12000
    assert len(payload["lines"]) == 12000

    H, W, _ = target.shape
    init_c = (
        torch.tensor(payload["bg_rgb"], device="cuda", dtype=torch.float32)
        .view(1, 1, 3)
        .expand(H, W, 3)
        .contiguous()
    )
    lines_t = torch.tensor(payload["lines"], device="cuda", dtype=torch.float32)
    rebuilt = hard_render_lines(
        init_c,
        lines_t,
        width=float(payload["line_width"]),
        alpha=float(payload["alpha"]),
    )
    max_diff = float((rebuilt - res["final_img"]).abs().max().item())
    print(f"  [Roundtrip] N={payload['num_lines']}, w={payload['line_width']}, a={payload['alpha']} | max_abs_diff={max_diff:.3e}")
    assert max_diff < 1e-5, f"lines.json roundtrip error too high: {max_diff}"


def main():
    verify_n_locked_and_json_roundtrip()

    recipes = [
        make_phase4_recipe("M1_locked_subopt", width=2.0, alpha=0.10, num_lines=8000),
        make_phase4_recipe("M2a_autostop_a08", width=1.6, alpha=0.08, num_lines=None),
        make_phase4_recipe("M2b_autostop_a04", width=1.6, alpha=0.04, num_lines=None),
        make_phase4_recipe("M3_full_auto", width=None, alpha=None, num_lines=None),
    ]

    targets = [
        ("流萤", "example/流萤.jpg"),
        ("芙宁娜", "example/芙宁娜.jpg"),
        ("胡桃", "example/胡桃.png"),
    ]
    for name, img_path in targets:
        run_ablation(
            img_path=img_path,
            recipes=recipes,
            out_grid_path=f"outputs/phase4/{name}/compare.png",
            long_edge=512,
            out_dir=f"outputs/phase4/{name}",
            verify_init_canvas=True,
        )


if __name__ == "__main__":
    main()
