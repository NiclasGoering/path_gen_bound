"""
Figure: Weight noise destroys the network's readout before the representation's
local class geometry.

Panel A: ReLU ResNet-18 noise sweep showing k-NN vs network accuracy.
Panel B: Grouped bars at sigma=0.01 across activations and label corruption.

Data source: results_postprocessed.json from the stability sweep pipeline.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ─────────────────────────── style ───────────────────────────────────

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'legend.fontsize': 7.5,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'text.usetex': False,
})

BLUE = '#0D26BF'
RED  = '#FE004D'
DARK = '#333333'
GRAY = '#aaaaaa'

# ─────────────────────────── data ────────────────────────────────────

RESULTS_PATH = Path(__file__).resolve().parent / 'stability_out' / 'results_postprocessed.json'
SIGMA_BAR = 0.01


def load_results():
    with RESULTS_PATH.open() as f:
        data = json.load(f)

    models = {model['label']: model for model in data['models']}

    def sigma_row(model_label, sigma):
        for row in models[model_label]['sigma_results']:
            if np.isclose(row['sigma'], sigma):
                return row
        raise KeyError(f'Missing sigma={sigma} for model {model_label}')

    relu_rows = [
        row for row in models['ReLU']['sigma_results']
        if row['sigma'] <= 0.1
    ]
    relu_sigmas = [row['sigma'] for row in relu_rows]
    relu_knn = [row['knn_acc'] for row in relu_rows]
    relu_net = [row['net_acc'] for row in relu_rows]

    act_labels = ['GELU', 'SiLU', 'ReLU', 'tanh']
    corr_labels = ['10% corr', '20% corr', '40% corr']
    act_models = [
        (label, sigma_row(label, SIGMA_BAR)['knn_acc'], sigma_row(label, SIGMA_BAR)['net_acc'])
        for label in act_labels
    ]
    corr_models = [
        (
            label.replace('% corr', '%\ncorr.'),
            sigma_row(label, SIGMA_BAR)['knn_acc'],
            sigma_row(label, SIGMA_BAR)['net_acc'],
        )
        for label in corr_labels
    ]

    return relu_sigmas, relu_knn, relu_net, act_models, corr_models


relu_sigmas, relu_knn, relu_net, act_models, corr_models = load_results()

# ─────────────────────────── figure ──────────────────────────────────

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(7.8, 2.35),
    gridspec_kw={'width_ratios': [1.15, 1.25]},
)

# ═══════════════════════════════════════════════════════════════════
# Panel A: ReLU noise sweep
# ═══════════════════════════════════════════════════════════════════

ax1.set_xscale('log')

# Shaded gap between the two curves
ax1.fill_between(
    relu_sigmas, relu_net, relu_knn,
    alpha=0.12, color=BLUE, zorder=1,
)

# k-NN accuracy curve
ax1.plot(
    relu_sigmas, relu_knn, 'o-',
    color=BLUE, markersize=3, linewidth=1.5,
    label='$k$-NN in repr. space', zorder=3,
)

# Network accuracy curve
ax1.plot(
    relu_sigmas, relu_net, 's--',
    color=RED, markersize=3, linewidth=1.5,
    label='Network predictions', zorder=3,
)

# Annotate the gap at sigma=0.01
sigma_mark = 0.01
sigma_row = next(row for row in zip(relu_sigmas, relu_knn, relu_net) if np.isclose(row[0], sigma_mark))
_, knn_at, net_at = sigma_row
ax1.annotate(
    '', xy=(sigma_mark, net_at + 0.01), xytext=(sigma_mark, knn_at - 0.01),
    arrowprops=dict(arrowstyle='<->', color=DARK, lw=1.0, shrinkA=0, shrinkB=0),
)
ax1.text(
    sigma_mark * 1.6, (knn_at + net_at) / 2,
    f'+{(knn_at - net_at) * 100:.0f} pp',
    fontsize=7.5, color=DARK, va='center', ha='left', fontweight='bold',
)

# Soft region shading: intact / transition / collapsed
ax1.axvspan(1e-4, 4e-3, alpha=0.05, color='#22AA22', zorder=0)
ax1.axvspan(4e-3, 0.018, alpha=0.05, color='#DD8800', zorder=0)
ax1.axvspan(0.018, 0.12, alpha=0.05, color='#CC2222', zorder=0)

ax1.text(7e-4, 0.04, 'intact', fontsize=6.5, color='#2d7d2d',
         ha='center', style='italic')
ax1.text(8.5e-3, 0.04, 'transition', fontsize=6.5, color='#b36b00',
         ha='center', style='italic')
ax1.text(0.055, 0.04, 'collapsed', fontsize=6.5, color='#a02020',
         ha='center', style='italic')

ax1.set_xlabel('Weight noise $\\sigma$')
ax1.set_ylabel('Accuracy')
ax1.set_xlim(8e-5, 0.12)
ax1.set_ylim(-0.02, 1.05)
ax1.legend(loc='center left', framealpha=0.92, edgecolor='#cccccc',
           bbox_to_anchor=(0.01, 0.55))
ax1.set_title('a)', fontweight='bold', loc='left', fontsize=10)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# ═══════════════════════════════════════════════════════════════════
# Panel B: Grouped bars at sigma=0.01
# ═══════════════════════════════════════════════════════════════════

all_models = act_models + corr_models
names    = [m[0] for m in all_models]
knn_vals = np.array([m[1] for m in all_models])
net_vals = np.array([m[2] for m in all_models])
gaps     = knn_vals - net_vals

# x positions: small gap between the two groups
x_pos = np.array([0, 1, 2, 3, 4.3, 5.3, 6.3])
width = 0.34

ax2.bar(
    x_pos - width / 2, knn_vals, width,
    color=BLUE, alpha=0.85, label='$k$-NN (repr.)',
    zorder=3, edgecolor='white', linewidth=0.5,
)
ax2.bar(
    x_pos + width / 2, net_vals, width,
    color=RED, alpha=0.85, label='Network (head)',
    zorder=3, edgecolor='white', linewidth=0.5,
)

# Gap annotations above each bar pair
for xp, kv, nv, gap in zip(x_pos, knn_vals, net_vals, gaps):
    ax2.text(
        xp, max(kv, nv) + 0.03,
        f'+{gap * 100:.0f}',
        fontsize=7, ha='center', va='bottom',
        color=DARK, fontweight='bold',
    )

# Dotted separator between the two groups
ax2.axvline(x=3.65, color=GRAY, linewidth=0.6, linestyle=':', zorder=1)

# Group labels below the x-axis
ax2.text(
    1.5, -0.22, 'activation functions',
    fontsize=7, ha='center', color='#666666', style='italic',
    transform=ax2.get_xaxis_transform(),
)
ax2.text(
    5.3, -0.22, 'label noise (ReLU)',
    fontsize=7, ha='center', color='#666666', style='italic',
    transform=ax2.get_xaxis_transform(),
)

ax2.set_ylabel('Accuracy at $\\sigma\\!=\\!0.01$')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(names, rotation=0, ha='center')
ax2.set_ylim(0, 1.15)
ax2.set_xlim(-0.6, 7.0)
ax2.legend(loc='upper right', framealpha=0.92, edgecolor='#cccccc')
ax2.set_title('b)', fontweight='bold', loc='left', fontsize=10)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# ─────────────────────────── save ────────────────────────────────────

plt.tight_layout(w_pad=2.0)
plt.savefig('fig_repr_stability.pdf', bbox_inches='tight')
plt.savefig('fig_repr_stability.png', bbox_inches='tight')
plt.savefig('fig_repr_stability.svg', bbox_inches='tight')
print("Saved fig_repr_stability.{pdf,png,svg}")
