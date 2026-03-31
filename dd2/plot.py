#!/usr/bin/env python3
"""
Plot the double descent decomposition figure.
Reads dd_results/dd_master.json and produces publication-quality plots.

Run after: python dd_experiment.py aggregate
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import os

RESULTS_PATH = "dd_results/dd_master.json"
OUTPUT_DIR = "dd_figures"


def load_results(path=RESULTS_PATH):
    with open(path) as f:
        return json.load(f)


def plot_main_figure(data, save_path=None):
    """
    The main 3-panel figure:
      A) Test error, Q1, Q2 vs width (log scale) — the decomposition
      B) Q1 vs width overlaid with test error — showing Q1 is monotone
      C) Scatter: Q1 predicts bound, width adds no information
    """
    summary = data["summary"]

    widths = np.array([r["width"] for r in summary])
    params = np.array([r["num_params"] for r in summary])
    train_acc = np.array([r["train_acc"] for r in summary])
    test_err = np.array([r["test_err"] for r in summary])
    q1 = np.array([r["Q1"] for r in summary])
    q2 = np.array([r["Q2"] for r in summary])
    q1q2 = np.array([r["Q1_plus_Q2"] for r in summary])
    interpolates = np.array([r["interpolates"] for r in summary])

    # Find interpolation threshold
    interp_idx = np.where(interpolates)[0]
    if len(interp_idx) > 0:
        threshold_width = widths[interp_idx[0]]
    else:
        threshold_width = None

    # --- Colours ---
    c_test = "#2D3142"       # dark charcoal for test error
    c_q1 = "#4361EE"         # blue for Q1 (representation)
    c_q2 = "#E63946"         # red for Q2 (readout)
    c_q1q2 = "#7B2D8E"       # purple for Q1+Q2
    c_train = "#90BE6D"      # green for train accuracy
    c_thresh = "#AAAAAA"     # grey for threshold line

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

    # =============================================
    # Panel A: The decomposition
    # =============================================
    ax = axes[0]
    ax.plot(widths, test_err, 'o-', color=c_test, ms=4, lw=1.8,
            label='Network test error', zorder=5)
    ax.plot(widths, q1, 's-', color=c_q1, ms=4, lw=1.8,
            label='Q1 (k-NN error = repr. quality)', zorder=4)
    ax.plot(widths, q2, '^-', color=c_q2, ms=4, lw=1.8,
            label='Q2 (k-NN ≠ network = readout gap)', zorder=4)
    ax.plot(widths, q1q2, 'D--', color=c_q1q2, ms=3, lw=1.0, alpha=0.6,
            label='Q1 + Q2 (upper bound)', zorder=3)

    if threshold_width:
        ax.axvline(threshold_width, color=c_thresh, ls='--', lw=1, alpha=0.7,
                   label=f'Interpolation threshold (w≈{threshold_width})')

    ax.set_xscale('log', base=2)
    ax.set_xlabel('Base width $k$')
    ax.set_ylabel('Error rate')
    ax.set_title('A. Double descent decomposes into\nrepresentation quality + readout fragility')
    ax.legend(fontsize=7, loc='upper right')
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.grid(True, alpha=0.2)

    # =============================================
    # Panel B: Q1 monotonicity
    # =============================================
    ax = axes[1]

    # Twin axis: Q1 on left, train acc on right
    ax.plot(widths, q1, 's-', color=c_q1, ms=5, lw=2,
            label='Q1 (repr. quality)', zorder=5)
    ax.plot(widths, test_err, 'o-', color=c_test, ms=4, lw=1.2, alpha=0.5,
            label='Test error', zorder=3)

    if threshold_width:
        ax.axvline(threshold_width, color=c_thresh, ls='--', lw=1, alpha=0.7)

    # Annotate monotonicity
    # Check if Q1 is actually monotonically decreasing
    q1_diffs = np.diff(q1)
    n_increases = (q1_diffs > 0.005).sum()  # small tolerance for noise
    if n_increases <= 2:
        monotone_text = "Q1 is approximately monotone"
    else:
        monotone_text = f"Q1 has {n_increases} increases"

    ax.text(0.05, 0.95, monotone_text, transform=ax.transAxes,
            fontsize=8, va='top', color=c_q1, fontweight='bold')

    ax.set_xscale('log', base=2)
    ax.set_xlabel('Base width $k$')
    ax.set_ylabel('Error rate')
    ax.set_title('B. Representation quality (Q1) through\nthe interpolation threshold')
    ax.legend(fontsize=8, loc='center right')
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.grid(True, alpha=0.2)

    # =============================================
    # Panel C: Q1 is the master variable
    # =============================================
    ax = axes[2]

    # Colour points by width to show width is irrelevant
    scatter = ax.scatter(q1, test_err, c=np.log2(widths), cmap='viridis',
                         s=50, edgecolors='white', linewidths=0.5, zorder=5)

    # Add diagonal for reference
    lims = [0, max(max(q1), max(test_err)) * 1.1]
    ax.plot(lims, lims, '--', color=c_thresh, lw=1, alpha=0.5, label='y = x')

    # Fit line
    from numpy.polynomial.polynomial import polyfit
    coeffs = polyfit(q1, test_err, 1)
    q1_fit = np.linspace(min(q1), max(q1), 100)
    test_fit = coeffs[0] + coeffs[1] * q1_fit
    ax.plot(q1_fit, test_fit, '-', color=c_q1, lw=1.5, alpha=0.5)

    # Correlation
    from scipy import stats
    rho, p = stats.spearmanr(q1, test_err)
    ax.text(0.05, 0.95, f'Spearman ρ = {rho:.3f}', transform=ax.transAxes,
            fontsize=9, va='top', fontweight='bold')

    cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label('log₂(width)', fontsize=8)

    ax.set_xlabel('Q1 (k-NN error in representation)')
    ax.set_ylabel('Network test error')
    ax.set_title('C. Q1 predicts test error;\nwidth adds no information')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_training_dynamics(data, widths_to_show=None, save_path=None):
    """
    Show Q1, Q2, test error evolution during training for selected widths.
    Focus on widths near the interpolation threshold.
    """
    full = data["full_results"]

    if widths_to_show is None:
        # Pick: one underfitting, one at threshold, one overfit, one very wide
        all_w = sorted(int(w) for w in full.keys())
        # Try to pick informative ones
        widths_to_show = []
        for target in [4, 10, 16, 32, 64]:
            closest = min(all_w, key=lambda w: abs(w - target))
            if closest not in widths_to_show:
                widths_to_show.append(closest)

    c_q1 = "#4361EE"
    c_q2 = "#E63946"
    c_test = "#2D3142"

    fig, axes = plt.subplots(1, len(widths_to_show), figsize=(4 * len(widths_to_show), 4),
                             sharey=True, dpi=150)
    if len(widths_to_show) == 1:
        axes = [axes]

    for ax, w in zip(axes, widths_to_show):
        wdata = full[str(w)]
        checkpoints = [cp for cp in wdata["checkpoints"] if "decomposition" in cp]

        if not checkpoints:
            ax.set_title(f'w={w} (no data)')
            continue

        epochs = [cp["epoch"] for cp in checkpoints]
        q1s = [cp["decomposition"]["Q1"] for cp in checkpoints]
        q2s = [cp["decomposition"]["Q2"] for cp in checkpoints]
        te = [cp["decomposition"]["net_test_err"] for cp in checkpoints]

        ax.plot(epochs, te, 'o-', color=c_test, ms=3, lw=1.5, label='Test err')
        ax.plot(epochs, q1s, 's-', color=c_q1, ms=3, lw=1.5, label='Q1')
        ax.plot(epochs, q2s, '^-', color=c_q2, ms=3, lw=1.5, label='Q2')

        ax.set_xlabel('Epoch')
        ax.set_title(f'w={w} ({wdata["num_params"]:,}p)', fontsize=10)
        ax.grid(True, alpha=0.2)
        if ax == axes[0]:
            ax.set_ylabel('Error rate')
            ax.legend(fontsize=7)

    plt.suptitle('Training dynamics of the Q1/Q2 decomposition', fontsize=12, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_params_vs_bound(data, save_path=None):
    """
    Scatter: parameter count vs test error and vs Q1.
    Shows that params predict nothing once you have Q1.
    """
    summary = data["summary"]

    params = np.array([r["num_params"] for r in summary])
    test_err = np.array([r["test_err"] for r in summary])
    q1 = np.array([r["Q1"] for r in summary])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), dpi=150)

    ax1.scatter(params, test_err, c="#2D3142", s=40, edgecolors='white', lw=0.5)
    ax1.set_xscale('log')
    ax1.set_xlabel('Number of parameters')
    ax1.set_ylabel('Network test error')
    ax1.set_title('Parameters vs test error\n(non-monotone = double descent)')
    ax1.grid(True, alpha=0.2)

    from scipy import stats
    rho1, _ = stats.spearmanr(params, test_err)
    ax1.text(0.05, 0.95, f'Spearman ρ = {rho1:.3f}', transform=ax1.transAxes,
             fontsize=9, va='top', fontweight='bold')

    ax2.scatter(params, q1, c="#4361EE", s=40, edgecolors='white', lw=0.5)
    ax2.set_xscale('log')
    ax2.set_xlabel('Number of parameters')
    ax2.set_ylabel('Q1 (k-NN error)')
    ax2.set_title('Parameters vs representation quality\n(monotone = no double descent in Q1)')
    ax2.grid(True, alpha=0.2)

    rho2, _ = stats.spearmanr(params, q1)
    ax2.text(0.05, 0.95, f'Spearman ρ = {rho2:.3f}', transform=ax2.transAxes,
             fontsize=9, va='top', fontweight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    data = load_results()
    print(f"Loaded {len(data['summary'])} widths")

    plot_main_figure(data, os.path.join(OUTPUT_DIR, "dd_decomposition_main.pdf"))
    plot_main_figure(data, os.path.join(OUTPUT_DIR, "dd_decomposition_main.png"))

    plot_training_dynamics(data, save_path=os.path.join(OUTPUT_DIR, "dd_training_dynamics.pdf"))
    plot_training_dynamics(data, save_path=os.path.join(OUTPUT_DIR, "dd_training_dynamics.png"))

    plot_params_vs_bound(data, save_path=os.path.join(OUTPUT_DIR, "dd_params_vs_bound.pdf"))
    plot_params_vs_bound(data, save_path=os.path.join(OUTPUT_DIR, "dd_params_vs_bound.png"))

    print("\nDone. Figures in:", OUTPUT_DIR)