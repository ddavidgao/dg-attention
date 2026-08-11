#!/usr/bin/env python3
"""Generate all figures for the DG Attention paper."""

import json
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from pathlib import Path

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE = "#2563eb"
ORANGE = "#ea580c"
GRAY = "#6b7280"
GREEN = "#16a34a"

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
DATA = Path(__file__).parent.parent / "h100_results"


# ── Helpers ────────────────────────────────────────────────────────────────
def parse_val_bpb(logpath):
    """Extract (step, val_bpb) pairs from a training log."""
    steps, bpbs = [], []
    for line in open(logpath):
        if "val_bpb:" in line and "step:" in line:
            parts = line.strip().split()
            step = int(parts[0].split(":")[1].split("/")[0])
            for p in parts:
                if p.startswith("val_bpb:"):
                    bpb = float(p.split(":")[1])
                    steps.append(step)
                    bpbs.append(bpb)
                    break
    return np.array(steps), np.array(bpbs)


# ═══════════════════════════════════════════════════════════════════════════
# Figure 1: BPB convergence curves (H100, 20K steps)
# ═══════════════════════════════════════════════════════════════════════════
def fig_convergence():
    std_steps, std_bpb = parse_val_bpb(DATA / "matched_standard.log")
    dg_steps, dg_bpb = parse_val_bpb(DATA / "dg_v41.log")

    # Skip step 0 (BPB ~4.1) to focus on the interesting range
    std_mask = std_steps > 0
    dg_mask = dg_steps > 0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 1]})

    # ── Left: full training curves ──
    ax1.plot(std_steps[std_mask], std_bpb[std_mask], color=BLUE, linewidth=1.8,
             label="Standard Attention", zorder=3)
    ax1.plot(dg_steps[dg_mask], dg_bpb[dg_mask], color=ORANGE, linewidth=1.8,
             label="DG Attention (v4.1)", zorder=3)

    # Mark warmdown phase
    ax1.axvspan(17000, 20000, alpha=0.08, color="gray", zorder=0)
    ax1.text(18500, 1.42, "warmdown", ha="center", fontsize=9, color=GRAY, style="italic")

    # Post-quant final points
    ax1.scatter([20000], [1.1516], color=BLUE, marker="*", s=120, zorder=5)
    ax1.scatter([20000], [1.1554], color=ORANGE, marker="*", s=120, zorder=5)
    ax1.annotate("1.152 (post-quant)", xy=(20000, 1.1516), xytext=(14500, 1.135),
                 fontsize=8.5, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax1.annotate("1.155 (post-quant)", xy=(20000, 1.1554), xytext=(14500, 1.17),
                 fontsize=8.5, color=ORANGE, arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))

    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Validation BPB")
    ax1.set_title("BPB Convergence — H100 Matched Comparison")
    ax1.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="#ddd")
    ax1.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K" if x >= 1000 else str(int(x))))
    ax1.set_xlim(0, 20500)

    # ── Right: zoomed delta ──
    # Interpolate DG onto standard's steps for delta
    common_steps = np.intersect1d(std_steps, dg_steps)
    common_steps = common_steps[common_steps > 0]
    std_common = np.array([std_bpb[std_steps == s][0] for s in common_steps])
    dg_common = np.array([dg_bpb[dg_steps == s][0] for s in common_steps])
    delta = dg_common - std_common  # positive = DG worse

    ax2.bar(range(len(common_steps)), delta * 1000, color=[ORANGE if d > 0 else GREEN for d in delta],
            alpha=0.7, width=0.8)
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.set_ylabel("Δ BPB (×10⁻³)")
    ax2.set_title("DG − Standard")
    ax2.set_xticks(range(0, len(common_steps), 8))
    ax2.set_xticklabels([f"{int(s/1000)}K" for s in common_steps[::8]], fontsize=8)
    ax2.set_xlabel("Step")

    # Add a note about max gap
    max_gap = np.max(np.abs(delta))
    ax2.text(0.95, 0.95, f"max |Δ| = {max_gap:.3f}", transform=ax2.transAxes,
             ha="right", va="top", fontsize=8.5, color=GRAY)

    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / "convergence.pdf")
    fig.savefig(OUT / "convergence.png")
    print(f"  → {OUT}/convergence.pdf")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# Figure 2: Variance ratio by layer
# ═══════════════════════════════════════════════════════════════════════════
def fig_variance_ratio():
    with open(DATA / "variance_ratio_matched_standard.json") as f:
        std_data = json.load(f)
    with open(DATA / "variance_ratio_dg.json") as f:
        dg_data = json.load(f)

    layers_std = [std_data[str(i)]["layer"] for i in range(len(std_data))]
    r_std = [std_data[str(i)]["r_ell"] for i in range(len(std_data))]
    layers_dg = [dg_data[str(i)]["layer"] for i in range(len(dg_data))]
    r_dg = [dg_data[str(i)]["r_ell"] for i in range(len(dg_data))]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    bar_width = 0.35
    x = np.arange(len(layers_std))

    bars_std = ax.bar(x - bar_width / 2, r_std, bar_width, label="Standard Attention",
                      color=BLUE, alpha=0.8, edgecolor="white", linewidth=0.5)
    bars_dg = ax.bar(x + bar_width / 2, r_dg, bar_width, label="DG Attention (v4.1)",
                     color=ORANGE, alpha=0.8, edgecolor="white", linewidth=0.5)

    # Reference line at r=1 (independent tokens)
    ax.axhline(1.0, color=GRAY, linewidth=1, linestyle="--", alpha=0.5)
    ax.text(len(layers_std) - 0.5, 1.03, "r = 1 (independent)", ha="right", fontsize=8, color=GRAY)

    # Annotate the dramatic layer 9 difference
    ax.annotate(f"r = {r_dg[9]:.2f}", xy=(9 + bar_width / 2, r_dg[9]),
                xytext=(9.8, 0.55), fontsize=9, color=ORANGE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))
    ax.annotate(f"r = {r_std[9]:.2f}", xy=(9 - bar_width / 2, r_std[9]),
                xytext=(7.2, 1.55), fontsize=9, color=BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2))

    # Alpha schedule on secondary axis
    alphas = [dg_data[str(i)]["alpha"] for i in range(len(dg_data))]
    ax2 = ax.twinx()
    ax2.plot(x, alphas, color=GRAY, linewidth=1.2, linestyle=":", marker=".", markersize=4, alpha=0.5)
    ax2.set_ylabel("Depth schedule α", color=GRAY, fontsize=10)
    ax2.set_ylim(-0.05, 1.1)
    ax2.tick_params(axis="y", labelcolor=GRAY, labelsize=9)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(GRAY)
    ax2.spines["right"].set_alpha(0.3)

    ax.set_xlabel("Layer")
    ax.set_ylabel("Variance Ratio  r = Var(Δp) / Var(p)")
    ax.set_title("Inter-Token Redundancy by Layer — H100, 20K Steps")
    ax.set_xticks(x)
    ax.set_xticklabels([str(l) for l in layers_std])
    ax.legend(loc="upper left", frameon=True, fancybox=False, edgecolor="#ddd")
    ax.set_ylim(0, 1.85)

    # Add gradient annotation
    grad_std = r_std[0] - r_std[-1]
    grad_dg = r_dg[0] - r_dg[-1]
    ax.text(0.02, 0.02, f"Gradient (r₀ − r₁₀):  Std = +{grad_std:.2f}   DG = +{grad_dg:.2f}  ({grad_dg/grad_std:.0%} steeper)",
            transform=ax.transAxes, fontsize=9, color="#374151",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f3f4f6", edgecolor="#d1d5db"))

    fig.tight_layout()
    fig.savefig(OUT / "variance_ratio.pdf")
    fig.savefig(OUT / "variance_ratio.png")
    print(f"  → {OUT}/variance_ratio.pdf")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# Figure 3: Depth schedule + mechanism diagram
# ═══════════════════════════════════════════════════════════════════════════
def fig_mechanism():
    fig, ax = plt.subplots(figsize=(6, 3.8))

    np.random.seed(42)

    # Simulate a deep layer where adjacent tokens are highly correlated
    n = 5000
    shared = np.random.randn(n) * 1.2
    noise_t = np.random.randn(n) * 0.35
    noise_prev = np.random.randn(n) * 0.35
    p_t = shared + noise_t
    p_prev = shared + noise_prev
    diff = p_t - p_prev  # concentrated around 0

    bins = np.linspace(-4, 4, 60)
    ax.hist(p_t, bins=bins, color=BLUE, alpha=0.45, density=True,
            label=r"Raw payload  $\mathbf{p}_t$", edgecolor="white", linewidth=0.3)
    ax.hist(diff, bins=bins, color=ORANGE, alpha=0.55, density=True,
            label=r"Differential  $\mathbf{p}_t - \mathbf{p}_{t-1}$", edgecolor="white", linewidth=0.3)

    # Add std markers
    std_raw = np.std(p_t)
    std_diff = np.std(diff)
    ax.axvline(-std_raw, color=BLUE, linewidth=1, linestyle="--", alpha=0.6)
    ax.axvline(std_raw, color=BLUE, linewidth=1, linestyle="--", alpha=0.6)
    ax.axvline(-std_diff, color=ORANGE, linewidth=1.2, linestyle="--", alpha=0.7)
    ax.axvline(std_diff, color=ORANGE, linewidth=1.2, linestyle="--", alpha=0.7)

    var_ratio = np.var(diff) / np.var(p_t)

    ax.set_xlabel("Value")
    ax.set_ylabel("Density")
    ax.set_title("Why Differentials Help: Value Distribution in a Deep Layer (Simulated)")
    ax.legend(loc="upper right", fontsize=10, frameon=True, fancybox=False, edgecolor="#ddd")
    ax.text(0.03, 0.88,
            f"Differential is {1/var_ratio:.1f}× more\nconcentrated (r = {var_ratio:.2f})",
            transform=ax.transAxes, fontsize=10, color=ORANGE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff7ed", edgecolor=ORANGE, alpha=0.8))

    fig.tight_layout()
    fig.savefig(OUT / "mechanism.pdf")
    fig.savefig(OUT / "mechanism.png")
    print(f"  → {OUT}/mechanism.pdf")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# Figure 4: Ablation — long-run trajectory + constant-alpha comparison
# ═══════════════════════════════════════════════════════════════════════════
def fig_ablation():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # ── Left: constant-alpha vs scheduled (from paper Table 5) ──
    variants = ["Standard", "Const α=0.5", "Const α=1.0", "DG Linear\n(2K steps)"]
    bpbs = [1.322, 1.338, 1.342, 1.349]
    colors = [BLUE, GRAY, GRAY, ORANGE]

    bars = ax1.barh(range(len(variants)), bpbs, color=colors, alpha=0.8, height=0.55,
                    edgecolor="white", linewidth=0.5)

    # Add value labels
    for i, (bar, bpb) in enumerate(zip(bars, bpbs)):
        ax1.text(bpb + 0.001, i, f"{bpb:.3f}", va="center", fontsize=10, fontweight="bold",
                 color=colors[i])

    ax1.set_yticks(range(len(variants)))
    ax1.set_yticklabels(variants, fontsize=10)
    ax1.set_xlabel("BPB (lower is better)")
    ax1.set_title("Depth Schedule is Necessary")
    ax1.set_xlim(1.31, 1.365)
    ax1.invert_yaxis()

    # ── Right: DG long-run trajectory ──
    steps = [2000, 2500, 3000, 3500, 4000, 5000]
    dg_bpb = [1.349, 1.334, 1.323, 1.315, 1.310, 1.304]
    std_baseline = 1.322

    ax2.plot(steps, dg_bpb, color=ORANGE, linewidth=2.2, marker="o", markersize=6,
             label="DG v4 (linear schedule)", zorder=3)
    ax2.axhline(std_baseline, color=BLUE, linewidth=1.5, linestyle="--",
                label=f"Standard baseline ({std_baseline})", zorder=2)

    # Mark crossover
    cross_x = 3000
    ax2.axvline(cross_x, color=GRAY, linewidth=0.8, linestyle=":", alpha=0.5)
    ax2.annotate("crossover\n(step ~3K)", xy=(cross_x, std_baseline),
                 xytext=(3600, 1.345), fontsize=9, color=GRAY,
                 arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.8))

    # Final improvement annotation
    ax2.annotate(f"1.304\n(−1.4%)", xy=(5000, 1.304), xytext=(4300, 1.295),
                 fontsize=10, color=ORANGE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1))

    # Shade the "DG winning" region
    ax2.fill_between([3000, 5000], 1.28, std_baseline, alpha=0.06, color=GREEN)

    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("BPB")
    ax2.set_title("DG Advantage Grows with Training")
    ax2.legend(loc="upper right", fontsize=9, frameon=True, fancybox=False, edgecolor="#ddd")
    ax2.set_ylim(1.29, 1.36)

    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / "ablation.pdf")
    fig.savefig(OUT / "ablation.png")
    print(f"  → {OUT}/ablation.pdf")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating figures...")
    fig_convergence()
    fig_variance_ratio()
    fig_mechanism()
    fig_ablation()
    print("Done.")
