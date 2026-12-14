import os
import sys

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
_CUR_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.abspath(os.path.join(_CUR_DIR, "..", "..", "src"))
for _p in (_CUR_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from export import (
    evaluate_hard_metrics,
    load_image_long_edge,
    make_comparison_grid,
    render_replay_mp4,
    save_lines_json,
    save_png,
)
from optimize import optimize_lines_global
from radon_greedy import radon_greedy_fit


def run_ceiling_for_image(name: str, img_path: str, configs: list[tuple[float, float, int]]):
    device = torch.device("cuda")
    target = load_image_long_edge(img_path, long_edge=512, device=device)
    H, W, _ = target.shape
    bg = torch.ones((H, W, 3), device=device, dtype=torch.float32)

    print(f"\n==================== Ceiling Sweep: {name} ({W}x{H}) ====================")
    rows = []
    panels_a = []
    panels_c = []
    best = None

    for width, alpha, N in configs:
        print(f"\n--- {name}: w={width}, alpha={alpha}, N={N} ---")
        lines_a, _, t_a = radon_greedy_fit(
            target, bg, num_lines=N, width=width, alpha=alpha, log_every=max(5000, N // 4)
        )
        img_a, m_a = evaluate_hard_metrics(target, bg, lines_a, width=width, alpha=alpha)
        m_a["time_s"] = t_a

        lines_c, _, t_c_opt = optimize_lines_global(
            target, bg, num_lines=N, width=width, alpha=alpha,
            init_lines=lines_a, steps=400, eval_every=100,
            log_prefix=f"{name}-w{width}-a{alpha}-N{N}",
        )
        img_c, m_c = evaluate_hard_metrics(target, bg, lines_c, width=width, alpha=alpha)
        m_c["time_s"] = t_a + t_c_opt
        m_c["opt_only_s"] = t_c_opt

        rows.append((f"{name} w={width} a={alpha} N={N} | A_Greedy", m_a))
        rows.append((f"{name} w={width} a={alpha} N={N} | C_WarmOpt", m_c))

        panels_a.append((f"A Greedy w={width} a={alpha} N={N}\nPSNR {m_a['psnr']:.2f}dB | SSIM {m_a['ssim']:.3f}", img_a))
        panels_c.append((f"C WarmOpt w={width} a={alpha} N={N}\nPSNR {m_c['psnr']:.2f}dB | SSIM {m_c['ssim']:.3f}", img_c))

        for tag, lns, im, met in [("A_Greedy", lines_a, img_a, m_a), ("C_WarmOpt", lines_c, img_c, m_c)]:
            if best is None or met["ssim"] > best["metrics"]["ssim"]:
                best = {
                    "tag": tag,
                    "width": width,
                    "alpha": alpha,
                    "N": N,
                    "lines": lns,
                    "img": im,
                    "metrics": met,
                }

    make_comparison_grid(f"outputs/ceiling_{name}.png", panels_a + panels_c, cols=len(configs))

    best_png = f"outputs/ceiling_best_{name}.png"
    best_json = f"outputs/ceiling_best_{name}.json"
    best_mp4 = f"outputs/ceiling_best_{name}.mp4"
    save_png(best_png, best["img"])
    save_lines_json(best_json, best["lines"], W, H, best["width"], best["alpha"], (1.0, 1.0, 1.0))
    print(
        f"\nRendering MP4 replay for best {name}: {best['tag']} "
        f"(w={best['width']}, a={best['alpha']}, N={best['N']}, PSNR={best['metrics']['psnr']:.2f} dB)..."
    )
    render_replay_mp4(best_json, best_mp4, num_frames=120, fps=30)
    return rows, best


def print_table(title: str, rows: list[tuple[str, dict]]):
    print(f"\n=== {title} ===")
    header = (
        f"{'Case':<40} | {'PSNR':>7} | {'SSIM':>6} | {'L1':>7} | {'EdgeL1':>7} | "
        f"{'White%':>6} | {'Surv%':>6} | {'Hits':>5} | {'Time(s)':>7}"
    )
    print(header)
    print("-" * len(header))
    for label, m in rows:
        print(
            f"{label:<40} | {m['psnr']:7.2f} | {m['ssim']:6.4f} | {m['l1']:7.4f} | {m['edge_l1']:7.4f} | "
            f"{100.0*m['near_white_ratio']:6.1f} | {100.0*m['early_survival']:6.2f} | "
            f"{m['mean_hits']:5.1f} | {m['time_s']:7.1f}"
        )


def main():
    os.makedirs("outputs", exist_ok=True)
    configs_firefly = [
        (1.6, 0.04, 20000),
        (1.2, 0.04, 20000),
        (1.0, 0.04, 20000),
        (1.0, 0.03, 30000),
    ]
    configs_furina = [
        (1.6, 0.04, 20000),
        (1.0, 0.04, 20000),
        (1.0, 0.03, 30000),
    ]

    rows_ff, best_ff = run_ceiling_for_image("流萤", "example/流萤.jpg", configs_firefly)
    rows_fn, best_fn = run_ceiling_for_image("芙宁娜", "example/芙宁娜.jpg", configs_furina)

    print_table("Visual Ceiling Sweep Results (Pure Hard Cutoff, White BG)", rows_ff + rows_fn)
    print(
        f"\nBest 流萤: {best_ff['tag']} (w={best_ff['width']}, a={best_ff['alpha']}, N={best_ff['N']}) "
        f"PSNR={best_ff['metrics']['psnr']:.2f} dB, SSIM={best_ff['metrics']['ssim']:.4f}"
    )
    print(
        f"Best 芙宁娜: {best_fn['tag']} (w={best_fn['width']}, a={best_fn['alpha']}, N={best_fn['N']}) "
        f"PSNR={best_fn['metrics']['psnr']:.2f} dB, SSIM={best_fn['metrics']['ssim']:.4f}"
    )


if __name__ == "__main__":
    main()
