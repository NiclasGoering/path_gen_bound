"""
Replicate Figure 2: The representation stability bridge.

Panel A: ReLU ResNet-18 noise curves (kNN acc, net acc, ||δh||/γ, σ* line)
Panel B: γ̄/ρ̄ vs collapse for the 7 original ResNet-18 models (absolute 90%)
         + new models as secondary layer

Usage:
    python plot_fig2.py --results results_with_rel.json
    python plot_fig2.py --results results_with_rel.json --panel-b-mode all
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats


# ─────────────────────── colors & markers ────────────────────────────

COLORS = {
    "relu": "#e74c3c", "silu": "#3498db", "gelu": "#2ecc71", "tanh": "#9b59b6",
    "relu_cf10": "#f1948a", "relu_cf20": "#ec7063", "relu_cf40": "#cd6155",
    "ffnn": "#e67e22",
    "resnet50_pretrained": "#1abc9c", "vit_b16_pretrained": "#2980b9",
    "dinov2_b14_pretrained": "#8e44ad",
    "relu_traj_ep1": "#fadbd8", "relu_traj_ep5": "#f1948a",
    "relu_traj_ep10": "#ec7063", "relu_traj_ep25": "#e74c3c",
    "relu_traj_ep50": "#cb4335", "relu_traj_ep100": "#b03a2e",
    "relu_traj_ep200": "#922b21",
}

FAMILY_MARKERS = {
    "cifar_resnet18": "o",
    "pretrained": "D",
    "ffnn": "s",
    "resnet18_traj": "^",
}

FAMILY_LABELS = {
    "cifar_resnet18": "CIFAR ResNet-18",
    "pretrained": "Pretrained (ImageNet)",
    "ffnn": "FFNN",
    "resnet18_traj": "Training trajectory",
}

# original 7 models for primary Panel B
PRIMARY_NAMES = {"relu", "silu", "gelu", "tanh", "relu_cf10", "relu_cf20", "relu_cf40"}


# ─────────────────────── Panel A ─────────────────────────────────────

def plot_panel_a(ax, relu_data):
    sr = relu_data["sigma_results"]
    gamma_bar = relu_data["gamma_bar"]
    rho_bar = relu_data["rho_bar"]
    s_star = gamma_bar / rho_bar

    sigmas = [r["sigma"] for r in sr]
    knn_acc = [r["knn_acc"] for r in sr]
    net_acc = [r["net_acc"] for r in sr]

    # compute ||δh||/γ ratio (cap at 6 for display)
    dh_over_gamma = []
    for r in sr:
        dh = r.get("mean_delta_h", 0)
        if dh is None or not math.isfinite(dh):
            dh_over_gamma.append(6.0)
        else:
            dh_over_gamma.append(min(dh / gamma_bar, 6.0))

    # secondary y-axis for perturbation/margin ratio
    ax2 = ax.twinx()

    # background regions
    ax.axvspan(sigmas[0], 3e-3, color="#d5f5e3", alpha=0.45, zorder=0)
    ax.axvspan(3e-3, 3e-2, color="#fcf3cf", alpha=0.55, zorder=0)
    ax.axvspan(3e-2, sigmas[-1], color="#fadbd8", alpha=0.5, zorder=0)

    # main curves
    ax.plot(sigmas, knn_acc, color="#2980b9", lw=2.5, marker="o", ms=3,
            label="k-NN accuracy (noisy repr.)", zorder=5)
    ax.plot(sigmas, net_acc, color="#e74c3c", lw=2.0, marker="s", ms=2.5, ls=":",
            label="Network accuracy", zorder=5)

    # perturbation/margin on secondary axis
    ax2.plot(sigmas, dh_over_gamma, color="#5d6d7e", lw=2.0, ls="--",
             label=r"$\|\delta h\|/\gamma$", zorder=4)

    # σ* vertical line
    ax.axvline(s_star, color="#34495e", lw=1.5, ls="--", zorder=3)
    ax.annotate(
        rf"$\sigma^*=\bar\gamma/\bar\rho$" + f"\n= {s_star:.4f}",
        xy=(s_star, 0.6), xytext=(s_star * 0.15, 0.65),
        fontsize=8.5, ha="center",
        arrowprops=dict(arrowstyle="->", color="#34495e", lw=1),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
    )

    # annotate the key point: at σ=0.01
    knn_at_01 = next(r["knn_acc"] for r in sr if r["sigma"] == 0.01)
    net_at_01 = next(r["net_acc"] for r in sr if r["sigma"] == 0.01)
    ax.annotate(
        f"k-NN: {knn_at_01*100:.0f}%\nNet: {net_at_01*100:.0f}%",
        xy=(0.01, knn_at_01), xytext=(0.018, 0.82),
        fontsize=8, ha="left",
        arrowprops=dict(arrowstyle="->", color="#333", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ccc", alpha=0.9),
    )

    # region labels
    ax.text(1.5e-4, 0.07, "intact", color="#145a32", fontsize=9.5, fontstyle="italic")
    ax.text(5.5e-3, 0.07, "transition", color="#7d6608", fontsize=9.5, fontstyle="italic")
    ax.text(7e-2, 0.07, "collapsed", color="#922b21", fontsize=9.5, fontstyle="italic")

    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel(r"Weight noise $\sigma$")
    ax.set_ylabel("Accuracy / bound value")
    ax.set_title(r"$\bf{A.}$  Representation stability under weight noise", loc="left", fontsize=11)

    ax2.set_ylim(-0.1, 6.5)
    ax2.set_ylabel(r"Perturbation / margin ratio", color="#5d6d7e")
    ax2.tick_params(axis="y", labelcolor="#5d6d7e")

    # add horizontal line at ratio = 1
    ax2.axhline(1.0, color="#5d6d7e", lw=0.8, ls=":", alpha=0.5)

    # combined legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left",
              frameon=False, fontsize=8.5)


# ─────────────────────── Panel B ─────────────────────────────────────

def plot_panel_b(ax, models, mode="primary", y_key="collapse_knn_90"):
    """
    mode="primary": only original 7 ResNet-18 models (absolute 90%)
    mode="all": all models with relative collapse, family-coded
    """
    use_rel = y_key.startswith("collapse_rel")

    # collect valid points
    points = []
    for m in models:
        x = m.get("s_star_old")  # γ̄/ρ̄
        y = m.get(y_key)
        if x is None or y is None or x <= 0 or y <= 0:
            continue
        if mode == "primary" and m["name"] not in PRIMARY_NAMES:
            continue
        points.append(m)

    if not points:
        ax.text(0.5, 0.5, "No valid points", transform=ax.transAxes, ha="center")
        return

    # scale to ×10⁻³ for readability
    scale = 1e3

    # ── scatter ──
    for m in points:
        x = m["s_star_old"] * scale
        y = m[y_key] * scale
        family = m.get("family", "cifar_resnet18")
        color = COLORS.get(m["name"], COLORS.get(m.get("act", ""), "#888"))
        marker = FAMILY_MARKERS.get(family, "o")
        size = 80 if family != "resnet18_traj" else 65

        ax.scatter(x, y, s=size, color=color, edgecolor="black", linewidth=0.8,
                   marker=marker, zorder=3)
        # label
        offset = (6, 6)
        if m["name"] in ("gelu", "silu"):
            offset = (6, -10)
        ax.annotate(m["label"], (x, y), textcoords="offset points",
                    xytext=offset, fontsize=8.5)

    # ── trajectory line (if mode=all and trajectory present) ──
    if mode == "all":
        traj = [m for m in points if m.get("family") == "resnet18_traj"]
        traj.sort(key=lambda m: m.get("checkpoint_epoch", 0))
        if len(traj) >= 2:
            tx = [m["s_star_old"] * scale for m in traj]
            ty = [m[y_key] * scale for m in traj]
            ax.plot(tx, ty, color="#999", lw=1.2, ls="--", zorder=2)

    # ── regression on primary models ──
    primary = [m for m in points if m["name"] in PRIMARY_NAMES]
    if len(primary) >= 3:
        px = np.array([m["s_star_old"] for m in primary])
        py = np.array([m[y_key] for m in primary])
        r, _ = stats.pearsonr(px, py)
        slope, intercept = np.polyfit(px, py, 1)
        xline = np.linspace(px.min() * 0.9, px.max() * 1.1, 100)
        ax.plot(xline * scale, (slope * xline + intercept) * scale,
                color="#2c3e50", lw=1.8, alpha=0.9, zorder=2)
        ax.text(0.04, 0.95, rf"$r = {r:.3f}$",
                transform=ax.transAxes, ha="left", va="top", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    # ── identity line ──
    all_x = [m["s_star_old"] * scale for m in points]
    all_y = [m[y_key] * scale for m in points]
    lo = min(min(all_x), min(all_y)) * 0.8
    hi = max(max(all_x), max(all_y)) * 1.1
    ax.plot([lo, hi], [lo, hi], color="#ccc", lw=1, ls=":", zorder=0)
    ax.text(hi * 0.85, hi * 0.78, r"$\sigma_{\rm collapse}=\sigma^*$",
            fontsize=8, color="#aaa", rotation=38)

    # ── annotation box ──
    ax.text(0.04, 0.18,
            r"$\bar\gamma/\bar\rho$ controls both:" "\n"
            r"$\bullet$ Our bound ($\gamma$ large $\Rightarrow$ Q1 small)" "\n"
            r"$\bullet$ PAC-Bayes ($s \ll \gamma/\rho$ sufficient)",
            transform=ax.transAxes, fontsize=8,
            bbox=dict(boxstyle="round,pad=0.35", fc="#f8f9f9", ec="#d5dbdb", alpha=0.95))

    # ── legend by family (only if mode=all) ──
    if mode == "all":
        handles = []
        for fam, marker in FAMILY_MARKERS.items():
            if any(m.get("family") == fam for m in points):
                handles.append(Line2D([0], [0], marker=marker, color="w",
                               markerfacecolor="#888", markeredgecolor="black",
                               markersize=7, label=FAMILY_LABELS.get(fam, fam)))
        if handles:
            ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8)

    # labels
    ax.set_xlabel(r"$\sigma^* = \bar\gamma\,/\,\bar\rho$  (predicted critical noise)  [$\times 10^{-3}$]")
    if use_rel:
        pct = y_key.replace("collapse_rel_", "")
        ax.set_ylabel(rf"$\sigma_{{\rm collapse}}$ (k-NN acc drops to {pct}% of clean)  [$\times 10^{{-3}}$]")
    else:
        ax.set_ylabel(r"$\sigma_{\rm collapse}$ (k-NN acc drops below 90%)  [$\times 10^{-3}$]")
    ax.set_title(r"$\bf{B.}$  Margin-to-sensitivity ratio predicts collapse", loc="left", fontsize=11)


# ─────────────────────── main ────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, help="Path to results JSON")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--panel-b-mode", choices=["primary", "all"], default="primary",
                   help="primary=original 7 models, all=all models with families")
    p.add_argument("--panel-b-y", default="collapse_knn_90",
                   help="Y-axis key: collapse_knn_90, collapse_rel_95, etc.")
    p.add_argument("--dpi", type=int, default=300)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.results) as f:
        data = json.load(f)
    models = data["models"]
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.results).parent

    # find ReLU model for Panel A
    relu = next((m for m in models if m["name"] == "relu"), models[0])

    # figure
    plt.rcParams.update({
        "font.family": "serif", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": True,
        "axes.labelsize": 11, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    })

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    plot_panel_a(ax0, relu)
    plot_panel_b(ax1, models, mode=args.panel_b_mode, y_key=args.panel_b_y)

    for ext in ["pdf", "png"]:
        p = out_dir / f"fig2_pac_bridge.{ext}"
        fig.savefig(p, dpi=args.dpi if ext == "png" else None, bbox_inches="tight")
        print(f"Saved: {p}")
    plt.close(fig)

    # print summary table
    print(f"\n{'Model':<22} {'γ̄':>7} {'ρ̄':>8} {'γ̄/ρ̄':>10} {'collapse':>10} {'family'}")
    print("-" * 75)
    y_key = args.panel_b_y
    for m in sorted(models, key=lambda m: m.get("s_star_old", 0)):
        y = m.get(y_key)
        ystr = f"{y:.6f}" if y and y > 0 else "N/A"
        print(f"{m['label']:<22} {m.get('gamma_bar',0):>7.2f} {m.get('rho_bar',0):>8.1f} "
              f"{m.get('s_star_old',0):>10.6f} {ystr:>10} {m.get('family','')}")


if __name__ == "__main__":
    main()