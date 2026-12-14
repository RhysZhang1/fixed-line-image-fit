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


def run_single_comparison(name: str, img_path: str, width: float = 1.6, alpha: float = 0.08, num_lines: int = 4000):
    device = torch.device("cuda")
    target = load_image_long_edge(img_path, long_edge=512, device=device)
    H, W, _ = target.shape
    bg = torch.ones((H, W, 3), device=device, dtype=torch.float32)

    print(f"\n==================== {name} ({W}x{H}, w={width}, alpha={alpha}, N={num_lines}) ====================")

    # A: Radon Greedy
    print("[Method A] Radon Greedy...")
    lines_a, _, t_a = radon_greedy_fit(
        target, bg, num_lines=num_lines, width=width, alpha=alpha, log_every=1000
    )
    img_a, m_a = evaluate_hard_metrics(target, bg, lines_a, width=width, alpha=alpha)
    m_a["time_s"] = t_a

    # B: Random Init + Global Diff Opt
    print("[Method B] Random Init + Global Diff Opt...")
    lines_b, _, t_b = optimize_lines_global(
        target, bg, num_lines=num_lines, width=width, alpha=alpha,
        init_lines=None, steps=500, eval_every=100, log_prefix=f"{name}-RandOpt"
    )
    img_b, m_b = evaluate_hard_metrics(target, bg, lines_b, width=width, alpha=alpha)
    m_b["time_s"] = t_b

    # C: Radon Warm-Start + Global Diff Opt
    print("[Method C] Radon Warm-Start + Global Diff Opt...")
    lines_c, _, t_c_opt = optimize_lines_global(
        target, bg, num_lines=num_lines, width=width, alpha=alpha,
        init_lines=lines_a, steps=350, eval_every=70, log_prefix=f"{name}-WarmOpt"
    )
    img_c, m_c = evaluate_hard_metrics(target, bg, lines_c, width=width, alpha=alpha)
    m_c["time_s"] = t_a + t_c_opt
    m_c["opt_only_s"] = t_c_opt

    panels = [
        (f"Target ({W}x{H})\nOrig Reference", target),
        (f"A: Radon Greedy\nPSNR {m_a['psnr']:.2f}dB | SSIM {m_a['ssim']:.3f}", img_a),
        (f"B: Rand+DiffOpt\nPSNR {m_b['psnr']:.2f}dB | SSIM {m_b['ssim']:.3f}", img_b),
        (f"C: Warm+DiffOpt\nPSNR {m_c['psnr']:.2f}dB | SSIM {m_c['ssim']:.3f}", img_c),
    ]
    out_grid = f"outputs/compare_{name}.png"
    make_comparison_grid(out_grid, panels, cols=4)

    save_png(f"outputs/{name}_A_greedy.png", img_a)
    save_png(f"outputs/{name}_B_rand_opt.png", img_b)
    save_png(f"outputs/{name}_C_warm_opt.png", img_c)

    # Save best of B/C/A
    candidates = [("A", lines_a, img_a, m_a), ("B", lines_b, img_b, m_b), ("C", lines_c, img_c, m_c)]
    best_tag, best_lines, best_img, best_m = max(candidates, key=lambda x: x[3]["psnr"])
    save_lines_json(f"outputs/best_{name}.json", best_lines, W, H, width, alpha, (1.0, 1.0, 1.0))

    return {
        "name": name,
        "H": H,
        "W": W,
        "target": target,
        "bg": bg,
        "A": (lines_a, img_a, m_a),
        "B": (lines_b, img_b, m_b),
        "C": (lines_c, img_c, m_c),
        "best_4k": (best_tag, best_lines, best_img, best_m),
    }


def run_optical_depth_study(base_res: dict, width: float = 1.6):
    name = base_res["name"]
    target = base_res["target"]
    bg = base_res["bg"]
    H, W = base_res["H"], base_res["W"]

    configs = [
        (4000, 0.08),
        (10000, 0.08),
        (10000, 0.04),
        (20000, 0.08),
        (20000, 0.04),
    ]

    records = []
    panels_a = []
    panels_c = []
    best_overall = base_res["best_4k"]

    for N, alpha in configs:
        if N == 4000 and abs(alpha - 0.08) < 1e-6:
            lines_a, img_a, m_a = base_res["A"]
            lines_c, img_c, m_c = base_res["C"]
        else:
            print(f"\n--- Optical Depth Study: {name} N={N}, alpha={alpha} ---")
            lines_a, _, t_a = radon_greedy_fit(
                target, bg, num_lines=N, width=width, alpha=alpha, log_every=max(2000, N // 5)
            )
            img_a, m_a = evaluate_hard_metrics(target, bg, lines_a, width=width, alpha=alpha)
            m_a["time_s"] = t_a

            lines_c, _, t_c_opt = optimize_lines_global(
                target, bg, num_lines=N, width=width, alpha=alpha,
                init_lines=lines_a, steps=350, eval_every=70, log_prefix=f"{name}-N{N}-a{alpha}"
            )
            img_c, m_c = evaluate_hard_metrics(target, bg, lines_c, width=width, alpha=alpha)
            m_c["time_s"] = t_a + t_c_opt
            m_c["opt_only_s"] = t_c_opt

        records.append((N, alpha, "A_Greedy", m_a))
        records.append((N, alpha, "C_WarmOpt", m_c))

        panels_a.append((f"A Greedy N={N}\na={alpha} | {m_a['psnr']:.2f}dB", img_a))
        panels_c.append((f"C WarmOpt N={N}\na={alpha} | {m_c['psnr']:.2f}dB", img_c))

        for tag, lns, im, met in [(f"A_N{N}_a{alpha}", lines_a, img_a, m_a), (f"C_N{N}_a{alpha}", lines_c, img_c, m_c)]:
            if met["psnr"] > best_overall[3]["psnr"]:
                best_overall = (tag, lns, im, met, N, alpha)

    # 2-row grid: top row A (Greedy), bottom row C (WarmOpt)
    grid_panels = [(f"Target ({W}x{H})\nReference", target)] + panels_a[:4] + [panels_a[4]] + panels_c
    # Better layout: 2 rows x 5 cols (A on row 1, C on row 2)
    make_comparison_grid(f"outputs/optical_depth_{name}.png", panels_a + panels_c, cols=5)

    # Save overall best JSON + PNG + MP4
    if len(best_overall) == 4:
        b_tag, b_lines, b_img, b_m = best_overall
        b_N, b_alpha = 4000, 0.08
    else:
        b_tag, b_lines, b_img, b_m, b_N, b_alpha = best_overall

    best_json = f"outputs/best_{name}_overall.json"
    save_lines_json(best_json, b_lines, W, H, width, b_alpha, (1.0, 1.0, 1.0))
    save_png(f"outputs/best_{name}_overall.png", b_img)
    print(f"\nRendering MP4 replay for best overall ({b_tag}, PSNR={b_m['psnr']:.2f} dB)...")
    render_replay_mp4(best_json, f"outputs/best_{name}.mp4", num_frames=120, fps=30)
    return records, (b_tag, b_N, b_alpha, b_m)


def print_metrics_table(title: str, rows: list[tuple[str, dict]]):
    print(f"\n=== {title} ===")
    header = (
        f"{'Case':<26} | {'PSNR':>7} | {'SSIM':>6} | {'L1':>7} | {'EdgeL1':>7} | "
        f"{'White%':>6} | {'Surv%':>6} | {'Hits':>5} | {'Time(s)':>7}"
    )
    print(header)
    print("-" * len(header))
    for label, m in rows:
        print(
            f"{label:<26} | {m['psnr']:7.2f} | {m['ssim']:6.4f} | {m['l1']:7.4f} | {m['edge_l1']:7.4f} | "
            f"{100.0*m['near_white_ratio']:6.1f} | {100.0*m['early_survival']:6.2f} | "
            f"{m['mean_hits']:5.1f} | {m['time_s']:7.1f}"
        )


def main():
    os.makedirs("outputs", exist_ok=True)

    res_firefly = run_single_comparison("流萤", "example/流萤.jpg", width=1.6, alpha=0.08, num_lines=4000)
    res_furina = run_single_comparison("芙宁娜", "example/芙宁娜.jpg", width=1.6, alpha=0.08, num_lines=4000)

    print_metrics_table(
        "Method Comparison (w=1.6, alpha=0.08, N=4000)",
        [
            ("流萤 / A: RadonGreedy", res_firefly["A"][2]),
            ("流萤 / B: Rand+DiffOpt", res_firefly["B"][2]),
            ("流萤 / C: Warm+DiffOpt", res_firefly["C"][2]),
            ("芙宁娜 / A: RadonGreedy", res_furina["A"][2]),
            ("芙宁娜 / B: Rand+DiffOpt", res_furina["B"][2]),
            ("芙宁娜 / C: Warm+DiffOpt", res_furina["C"][2]),
        ],
    )

    od_records, best_info = run_optical_depth_study(res_firefly, width=1.6)
    print_metrics_table(
        "Optical Depth Study on 流萤 (w=1.6)",
        [(f"N={N}, a={a:.2f} | {mth}", m) for N, a, mth, m in od_records],
    )
    print(f"\nBest overall on 流萤: {best_info[0]} (N={best_info[1]}, alpha={best_info[2]}, PSNR={best_info[3]['psnr']:.2f} dB)")


if __name__ == "__main__":
    main()
