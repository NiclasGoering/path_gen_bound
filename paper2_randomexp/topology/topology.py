#!/usr/bin/env python3
"""
Topological Analysis of Gate Codes: Persistence Homology + Occam Bound Designs
==============================================================================

This script:
1. Loads two trained FFNN checkpoints (.pt files): Normal and Reg10
2. Extracts binary gate codes (full-network and last-layer) on the training set
3. Computes pairwise Hamming distance matrices
4. Computes H0 and H1 persistent homology via the Vietoris-Rips filtration
5. Splits H0 merge events into within-class vs between-class
6. Computes the persistence gap Delta
7. For a grid of radii r, builds 4 decoder designs and evaluates:
       Design 1: Component-label decoder (topology-only)
       Design 2: Anchor-based decoder (greedy semantic cover)
       Design 3: Topology-guided hybrid (per-component anchors)
       Design 4: Persistence-weighted decoder (nearest-neighbour within components)
   For each: training error, code length L(r), KL bound, Hoeffding bound
8. Produces publication-quality figures:
       Fig 1: H0 persistence diagrams (Normal vs Reg10), class-coloured merges
       Fig 2: H1 persistence diagrams
       Fig 3: Betti curves beta_0(r) and beta_1(r)
       Fig 4: Persistence gap Delta over radius
       Fig 5: Code length L(r) for all 4 designs
       Fig 6: KL upper bound for all 4 designs
       Fig 7: Training error for all 4 designs
       Fig 8: Combined: bound vs r for all designs (the money plot)

All configuration is in main(). No argparse. Edit the constants at the top of main().

Requirements:
    pip install torch torchvision numpy scipy matplotlib ripser persim scikit-learn pyyaml

If ripser is unavailable, falls back to a custom single-linkage H0 computation
(H1 will be skipped with a warning).
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.special import comb as scipy_comb
from sklearn.neighbors import NearestNeighbors

# ══════════════════════════════════════════════════════════════════════════════
# MODEL DEFINITION (must match training code exactly)
# ══════════════════════════════════════════════════════════════════════════════

def apply_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    if activation == "relu":
        return F.relu(x)
    if activation in ("silu", "swish"):
        return F.silu(x)
    if activation == "gelu":
        return F.gelu(x)
    if activation == "gaussian":
        return torch.exp(-(x.square()))
    return torch.tanh(x)


class FFNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, depth: int,
                 activation: str, num_classes: int = 10) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.activation = activation.strip().lower()
        self.num_classes = num_classes
        layers = []
        dim = input_dim
        for _ in range(depth):
            layers.append(nn.Linear(dim, hidden_dim))
            dim = hidden_dim
        self.hidden_layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = apply_activation(layer(x), self.activation)
        return self.output_layer(x)

    def forward_with_preactivations(self, x: torch.Tensor):
        x = x.view(x.size(0), -1)
        preactivations = []
        for layer in self.hidden_layers:
            z = layer(x)
            preactivations.append(z)
            x = apply_activation(z, self.activation)
        return self.output_layer(x), preactivations


def load_model_from_checkpoint(ckpt_path: str, device: torch.device) -> Tuple[FFNN, dict]:
    """Load a model from a .pt checkpoint saved by the training script."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mc = ckpt["model_config"]
    model = FFNN(
        input_dim=mc["input_dim"],
        hidden_dim=mc["hidden_dim"],
        depth=mc["depth"],
        activation=mc["activation"],
        num_classes=mc["num_classes"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    info = {
        "train_accuracy": ckpt.get("train_accuracy"),
        "test_accuracy": ckpt.get("test_accuracy"),
        "config": ckpt.get("config", {}),
    }
    return model, info


# ══════════════════════════════════════════════════════════════════════════════
# GATE CODE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def extract_gate_codes(
    model: FFNN,
    loader: DataLoader,
    device: torch.device,
    max_samples: int = 999999,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract binary gate codes from the model on the given data loader.

    Returns:
        gates_full: (n, D_full) uint8 array, binary gate code across ALL layers
        gates_last: (n, D_last) uint8 array, binary gate code of LAST hidden layer only
        labels: (n,) int array of true labels
        logits: (n, K) float array of model logits
    """
    all_gates_full = []
    all_gates_last = []
    all_labels = []
    all_logits = []
    n_collected = 0

    for x_batch, y_batch in loader:
        if n_collected >= max_samples:
            break
        x_batch = x_batch.to(device, non_blocking=True)
        logits_batch, preacts = model.forward_with_preactivations(x_batch)

        batch_gates_per_layer = []
        for z in preacts:
            # Sign-preserving: gate = 1 if pre-activation > 0
            g = (z > 0).cpu().numpy().astype(np.uint8)
            batch_gates_per_layer.append(g)

        gates_full_batch = np.concatenate(batch_gates_per_layer, axis=1)
        gates_last_batch = batch_gates_per_layer[-1]

        remaining = max_samples - n_collected
        gates_full_batch = gates_full_batch[:remaining]
        gates_last_batch = gates_last_batch[:remaining]
        y_np = y_batch.numpy()[:remaining]
        logits_np = logits_batch.cpu().numpy()[:remaining]

        all_gates_full.append(gates_full_batch)
        all_gates_last.append(gates_last_batch)
        all_labels.append(y_np)
        all_logits.append(logits_np)
        n_collected += gates_full_batch.shape[0]

    gates_full = np.concatenate(all_gates_full, axis=0)
    gates_last = np.concatenate(all_gates_last, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    logits = np.concatenate(all_logits, axis=0)

    return gates_full, gates_last, labels, logits


# ══════════════════════════════════════════════════════════════════════════════
# HAMMING DISTANCE COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_hamming_distance_matrix(gates: np.ndarray) -> np.ndarray:
    """
    Compute the pairwise Hamming distance matrix.
    Returns raw Hamming distances (integer counts of differing bits).
    For normalised distances, divide by gates.shape[1].
    """
    n = gates.shape[0]
    # Use float32 for matrix multiplication efficiency
    G = gates.astype(np.float32)
    # Hamming distance = number of positions where bits differ
    # d(i,j) = sum_k (g_ik XOR g_jk) = sum_k g_ik + sum_k g_jk - 2 * sum_k g_ik*g_jk
    row_sums = G.sum(axis=1)  # (n,)
    gram = G @ G.T  # (n, n)
    dist = row_sums[:, None] + row_sums[None, :] - 2 * gram
    dist = np.clip(dist, 0, None)  # numerical safety
    np.fill_diagonal(dist, 0.0)
    return dist


# ══════════════════════════════════════════════════════════════════════════════
# PERSISTENT HOMOLOGY
# ══════════════════════════════════════════════════════════════════════════════

def compute_persistence_h0_from_linkage(
    dist_matrix: np.ndarray,
    labels: np.ndarray,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    Compute H0 persistence from single-linkage clustering.

    Returns:
        diagram_h0: (n-1, 2) array of (birth, death) pairs. All births are 0.
        merge_types: list of 'within' or 'between' for each merge event
        linkage_matrix: the scipy linkage matrix
    """
    n = dist_matrix.shape[0]
    condensed = squareform(dist_matrix, checks=False)
    Z = linkage(condensed, method="single")

    # Track which cluster has which labels
    # Initially, cluster i contains only point i with label labels[i]
    cluster_labels: Dict[int, np.ndarray] = {}
    for i in range(n):
        cluster_labels[i] = np.array([labels[i]])

    diagram_h0 = []
    merge_types = []

    for step_idx in range(Z.shape[0]):
        c1 = int(Z[step_idx, 0])
        c2 = int(Z[step_idx, 1])
        merge_dist = float(Z[step_idx, 2])

        labs1 = cluster_labels[c1]
        labs2 = cluster_labels[c2]

        # Majority label of each merging component
        def majority(arr):
            vals, counts = np.unique(arr, return_counts=True)
            return vals[np.argmax(counts)]

        maj1 = majority(labs1)
        maj2 = majority(labs2)

        if maj1 == maj2:
            merge_types.append("within")
        else:
            merge_types.append("between")

        # The dying component is the smaller one (born at 0, dies at merge_dist)
        diagram_h0.append([0.0, merge_dist])

        new_id = n + step_idx
        cluster_labels[new_id] = np.concatenate([labs1, labs2])
        # Free memory
        del cluster_labels[c1]
        del cluster_labels[c2]

    diagram_h0 = np.array(diagram_h0)
    return diagram_h0, merge_types, Z


def try_ripser_persistence(dist_matrix: np.ndarray, max_dim: int = 1,
                           max_samples: int = 2000) -> Optional[dict]:
    """
    Try to compute persistence using ripser. Returns None if ripser unavailable.
    Subsamples if n > max_samples for computational feasibility.
    """
    try:
        from ripser import ripser
    except ImportError:
        return None

    n = dist_matrix.shape[0]
    if n > max_samples:
        idx = np.random.choice(n, max_samples, replace=False)
        idx.sort()
        sub_dist = dist_matrix[np.ix_(idx, idx)]
    else:
        idx = np.arange(n)
        sub_dist = dist_matrix

    result = ripser(sub_dist, maxdim=max_dim, distance_matrix=True)
    result["subsample_idx"] = idx
    return result


# ══════════════════════════════════════════════════════════════════════════════
# PERSISTENCE GAP COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_persistence_gap(
    diagram_h0: np.ndarray,
    merge_types: List[str],
    labels: np.ndarray,
    num_classes: int = 10,
) -> Dict[str, Any]:
    """
    Compute the persistence gap from H0 diagram with class-labelled merges.

    Returns dict with:
        r_within_per_class: dict mapping class -> max within-class merge radius
        r_within_max: max over classes of r_within(c)
        r_between_first: radius of first between-class merge
        persistence_gap: Delta = r_between_first - r_within_max
        within_deaths: array of within-class death radii
        between_deaths: array of between-class death radii
    """
    within_deaths = []
    between_deaths = []

    for i, mt in enumerate(merge_types):
        death = diagram_h0[i, 1]
        if mt == "within":
            within_deaths.append(death)
        else:
            between_deaths.append(death)

    within_deaths = np.array(within_deaths) if within_deaths else np.array([0.0])
    between_deaths = np.array(between_deaths) if between_deaths else np.array([np.inf])

    r_within_max = float(np.max(within_deaths))
    r_between_first = float(np.min(between_deaths))
    gap = r_between_first - r_within_max

    return {
        "r_within_max": r_within_max,
        "r_between_first": r_between_first,
        "persistence_gap": gap,
        "within_deaths": within_deaths,
        "between_deaths": between_deaths,
        "n_within_merges": len(within_deaths),
        "n_between_merges": len(between_deaths),
    }


# ══════════════════════════════════════════════════════════════════════════════
# BETTI NUMBER COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_betti_curve(diagram: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Compute beta_k(r) for each radius in radii from a persistence diagram."""
    betti = np.zeros(len(radii), dtype=int)
    for i, r in enumerate(radii):
        alive = np.sum((diagram[:, 0] <= r) & (diagram[:, 1] > r))
        betti[i] = alive
    return betti


# ══════════════════════════════════════════════════════════════════════════════
# OCCAM BOUND COMPUTATIONS
# ══════════════════════════════════════════════════════════════════════════════

def kl_bernoulli(q: float, p: float) -> float:
    """KL divergence kl(q || p) for Bernoulli distributions."""
    if q <= 0:
        return -math.log(max(1 - p, 1e-15))
    if q >= 1:
        return -math.log(max(p, 1e-15))
    if p <= 0 or p >= 1:
        return float("inf")
    return q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))


def kl_inv_upper(q: float, budget: float) -> float:
    """Compute kl_inv_+(q, budget): largest p in [q, 1] s.t. kl(q||p) <= budget."""
    if budget <= 0:
        return q
    lo, hi = q, 1.0 - 1e-12
    for _ in range(64):  # bisection
        mid = (lo + hi) / 2
        if kl_bernoulli(q, mid) <= budget:
            lo = mid
        else:
            hi = mid
    return lo


def hoeffding_bound(q: float, budget: float) -> float:
    """Hoeffding-style bound: q + sqrt(budget / 2)."""
    return min(1.0, q + math.sqrt(budget / 2))


def log2_comb(n: int, k: int) -> float:
    """Compute log2(C(n,k)) safely."""
    if k <= 0 or k >= n:
        return 0.0
    return float(np.log2(scipy_comb(n, k, exact=False)))


# ══════════════════════════════════════════════════════════════════════════════
# DECODER DESIGNS
# ══════════════════════════════════════════════════════════════════════════════

def get_components_at_radius(Z: np.ndarray, n: int, r: float) -> np.ndarray:
    """
    Given a single-linkage matrix Z and threshold r, return cluster assignments.
    Returns array of shape (n,) with integer cluster labels.
    """
    if r <= 0:
        return np.arange(n)
    clusters = fcluster(Z, t=r, criterion="distance")
    return clusters - 1  # 0-indexed


def component_majority_labels(
    clusters: np.ndarray, labels: np.ndarray, num_classes: int
) -> Tuple[Dict[int, int], Dict[int, float]]:
    """
    For each cluster, compute majority label and impurity.
    Returns:
        comp_labels: dict cluster_id -> majority label
        comp_impurity: dict cluster_id -> impurity (1 - max class fraction)
    """
    comp_labels = {}
    comp_impurity = {}
    for cid in np.unique(clusters):
        mask = clusters == cid
        cls_labels = labels[mask]
        vals, counts = np.unique(cls_labels, return_counts=True)
        maj_idx = np.argmax(counts)
        comp_labels[cid] = int(vals[maj_idx])
        comp_impurity[cid] = 1.0 - float(counts[maj_idx]) / float(len(cls_labels))
    return comp_labels, comp_impurity


def evaluate_design1_component_label(
    clusters: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    n_radii_searched: int,
    n_layer_subsets: int = 2,
) -> Dict[str, float]:
    """
    Design 1: Component-label decoder.
    Each component predicts its majority label.
    Code length = log2(|R|) + beta_0 * log2(K) + L_sel
    """
    comp_labels, comp_impurity = component_majority_labels(clusters, labels, num_classes)
    n = len(labels)
    beta_0 = len(comp_labels)

    # Predict
    preds = np.array([comp_labels[clusters[i]] for i in range(n)])
    train_error = float(np.mean(preds != labels))

    # Code length
    L_sel = math.log2(max(n_layer_subsets, 1))
    L = math.log2(max(n_radii_searched, 1)) + beta_0 * math.log2(max(num_classes, 2)) + L_sel

    budget = (L * math.log(2) + math.log(n + 1)) / n
    kl_bound = kl_inv_upper(train_error, budget)
    hoeff_bound = hoeffding_bound(train_error, budget)

    return {
        "design": "D1_component_label",
        "train_error": train_error,
        "code_length_bits": L,
        "beta_0": beta_0,
        "kl_bound": kl_bound,
        "hoeffding_bound": hoeff_bound,
        "budget": budget,
        "avg_impurity": float(np.mean(list(comp_impurity.values()))) if comp_impurity else 0.0,
    }


def evaluate_design2_anchor_greedy(
    gates: np.ndarray,
    labels: np.ndarray,
    dist_matrix: np.ndarray,
    r: float,
    num_classes: int,
    max_anchors: int = 500,
    n_radii_searched: int = 50,
    n_layer_subsets: int = 2,
) -> Dict[str, float]:
    """
    Design 2: Greedy anchor-based decoder (your existing semantic cover).
    Greedily select anchors to maximise coverage of class-pure balls.
    """
    n = len(labels)
    covered = np.zeros(n, dtype=bool)
    anchors = []
    anchor_labels_list = []

    for _ in range(max_anchors):
        best_idx = -1
        best_score = -1
        for candidate in range(n):
            if covered[candidate]:
                continue
            ball_mask = dist_matrix[candidate] <= r
            ball_labels = labels[ball_mask]
            if len(ball_labels) == 0:
                continue
            vals, counts = np.unique(ball_labels, return_counts=True)
            maj_count = int(np.max(counts))
            # Score = number of uncovered points correctly classified
            uncovered_in_ball = ball_mask & (~covered)
            correct_uncovered = np.sum(labels[uncovered_in_ball] == vals[np.argmax(counts)])
            if correct_uncovered > best_score:
                best_score = correct_uncovered
                best_idx = candidate
        if best_idx < 0 or best_score <= 0:
            break
        ball_mask = dist_matrix[best_idx] <= r
        vals, counts = np.unique(labels[ball_mask], return_counts=True)
        maj_label = vals[np.argmax(counts)]
        anchors.append(best_idx)
        anchor_labels_list.append(int(maj_label))
        covered |= ball_mask

    M = len(anchors)
    if M == 0:
        return {
            "design": "D2_anchor_greedy",
            "train_error": 1.0,
            "code_length_bits": 0.0,
            "M": 0,
            "kl_bound": 1.0,
            "hoeffding_bound": 1.0,
            "budget": 0.0,
        }

    # Predict: nearest anchor
    anchor_gates = gates[anchors]
    anchor_labels_arr = np.array(anchor_labels_list)

    # Compute distances from all points to anchors
    # Use Hamming distance
    preds = np.full(n, -1, dtype=int)
    for i in range(n):
        dists_to_anchors = np.array([dist_matrix[i, a] for a in anchors])
        nearest = np.argmin(dists_to_anchors)
        preds[i] = anchor_labels_arr[nearest]

    train_error = float(np.mean(preds != labels))

    # Code length: log2 C(n, M) + M * log2(K) + log2(|R|) + L_sel
    L_sel = math.log2(max(n_layer_subsets, 1))
    L = log2_comb(n, M) + M * math.log2(max(num_classes, 2)) + math.log2(max(n_radii_searched, 1)) + L_sel

    budget = (L * math.log(2) + math.log(n + 1)) / n
    kl_bound = kl_inv_upper(train_error, budget)
    hoeff_bound = hoeffding_bound(train_error, budget)

    return {
        "design": "D2_anchor_greedy",
        "train_error": train_error,
        "code_length_bits": L,
        "M": M,
        "kl_bound": kl_bound,
        "hoeffding_bound": hoeff_bound,
        "budget": budget,
    }


def evaluate_design3_topology_guided(
    clusters: np.ndarray,
    gates: np.ndarray,
    labels: np.ndarray,
    dist_matrix: np.ndarray,
    r: float,
    num_classes: int,
    max_anchors_per_component: int = 20,
    n_radii_searched: int = 50,
    n_layer_subsets: int = 2,
) -> Dict[str, float]:
    """
    Design 3: Topology-guided hybrid.
    Use H0 components to partition, then select sub-anchors within each component.
    Code length = log2(|R|) + sum_alpha log2(C(n_alpha, m_alpha)) + M*log2(K) + L_sel
    """
    n = len(labels)
    unique_clusters = np.unique(clusters)
    total_M = 0
    total_log2_comb = 0.0
    all_anchors = []
    all_anchor_labels = []

    for cid in unique_clusters:
        mask = clusters == cid
        comp_indices = np.where(mask)[0]
        n_alpha = len(comp_indices)
        comp_labels = labels[comp_indices]

        # Majority label for this component
        vals, counts = np.unique(comp_labels, return_counts=True)
        maj_label = vals[np.argmax(counts)]

        # Select sub-anchors greedily within component
        if n_alpha <= max_anchors_per_component:
            # Use centroid: point with minimum total Hamming distance to others in component
            sub_dist = dist_matrix[np.ix_(comp_indices, comp_indices)]
            centroid_local = np.argmin(sub_dist.sum(axis=1))
            selected = [comp_indices[centroid_local]]
        else:
            # Greedy: pick the point that covers the most uncovered component members
            sub_dist = dist_matrix[np.ix_(comp_indices, comp_indices)]
            covered_local = np.zeros(n_alpha, dtype=bool)
            selected = []
            sub_r = r  # use same radius
            for _ in range(max_anchors_per_component):
                best_local = -1
                best_coverage = 0
                for j in range(n_alpha):
                    if covered_local[j]:
                        continue
                    ball = (sub_dist[j] <= sub_r) & (~covered_local)
                    cov = np.sum(ball)
                    if cov > best_coverage:
                        best_coverage = cov
                        best_local = j
                if best_local < 0 or best_coverage <= 0:
                    break
                selected.append(comp_indices[best_local])
                covered_local |= (sub_dist[best_local] <= sub_r)
            if not selected:
                selected = [comp_indices[0]]

        m_alpha = len(selected)
        total_M += m_alpha
        total_log2_comb += log2_comb(n_alpha, m_alpha)
        for s in selected:
            all_anchors.append(s)
            all_anchor_labels.append(int(maj_label))

    # Predict: nearest anchor
    anchor_labels_arr = np.array(all_anchor_labels)
    preds = np.full(n, -1, dtype=int)
    for i in range(n):
        dists_to_anchors = np.array([dist_matrix[i, a] for a in all_anchors])
        nearest = np.argmin(dists_to_anchors)
        preds[i] = anchor_labels_arr[nearest]

    train_error = float(np.mean(preds != labels))

    L_sel = math.log2(max(n_layer_subsets, 1))
    L = total_log2_comb + total_M * math.log2(max(num_classes, 2)) + math.log2(max(n_radii_searched, 1)) + L_sel

    budget = (L * math.log(2) + math.log(n + 1)) / n
    kl_bound = kl_inv_upper(train_error, budget)
    hoeff_bound = hoeffding_bound(train_error, budget)

    return {
        "design": "D3_topology_guided",
        "train_error": train_error,
        "code_length_bits": L,
        "M": total_M,
        "kl_bound": kl_bound,
        "hoeffding_bound": hoeff_bound,
        "budget": budget,
    }


def evaluate_design4_persistence_weighted(
    clusters: np.ndarray,
    labels: np.ndarray,
    dist_matrix: np.ndarray,
    r: float,
    num_classes: int,
    n_radii_searched: int = 50,
    n_margin_values: int = 10,
    n_layer_subsets: int = 2,
) -> Dict[str, float]:
    """
    Design 4: Persistence-weighted decoder.
    Classify by nearest training point; if within r of a component, use component label.
    Fallback: nearest-neighbour label.
    Code length is very short: log2(|R|) + log2(|M_grid|) + K*log2(K) + L_sel + 1 (fallback bit)
    """
    n = len(labels)
    comp_labels_dict, _ = component_majority_labels(clusters, labels, num_classes)

    # For each point, find nearest training point
    preds = np.full(n, -1, dtype=int)
    for i in range(n):
        # Nearest training neighbour (excluding self)
        dists = dist_matrix[i].copy()
        dists[i] = np.inf
        nn_idx = np.argmin(dists)
        nn_dist = dists[nn_idx]

        if nn_dist <= r:
            # Within range: use component label of nearest neighbour
            preds[i] = comp_labels_dict[clusters[nn_idx]]
        else:
            # Fallback: use label of nearest neighbour
            preds[i] = labels[nn_idx]

    train_error = float(np.mean(preds != labels))

    L_sel = math.log2(max(n_layer_subsets, 1))
    L = (math.log2(max(n_radii_searched, 1))
         + math.log2(max(n_margin_values, 1))
         + num_classes * math.log2(max(num_classes, 2))
         + L_sel
         + 1)  # 1 bit for fallback strategy

    budget = (L * math.log(2) + math.log(n + 1)) / n
    kl_bound = kl_inv_upper(train_error, budget)
    hoeff_bound = hoeffding_bound(train_error, budget)

    return {
        "design": "D4_persistence_weighted",
        "train_error": train_error,
        "code_length_bits": L,
        "kl_bound": kl_bound,
        "hoeffding_bound": hoeff_bound,
        "budget": budget,
    }


# ══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

# Scientific colour palette
COL_NORMAL = "#2563eb"     # cobalt blue
COL_REG10 = "#dc2626"      # crimson red
COL_WITHIN = "#059669"      # teal green
COL_BETWEEN = "#dc2626"     # crimson red
COL_D1 = "#2563eb"
COL_D2 = "#7c3aed"
COL_D3 = "#059669"
COL_D4 = "#ea580c"


def plot_persistence_diagrams_h0(
    diag_normal, types_normal, gap_normal,
    diag_reg10, types_reg10, gap_reg10,
    title_suffix: str,
    save_path: str,
):
    """Plot H0 persistence diagrams side by side with within/between colouring."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, diag, types, gap_info, name, col in [
        (axes[0], diag_normal, types_normal, gap_normal, "Normal", COL_NORMAL),
        (axes[1], diag_reg10, types_reg10, gap_reg10, "Reg10", COL_REG10),
    ]:
        within_deaths = [diag[i, 1] for i, t in enumerate(types) if t == "within"]
        between_deaths = [diag[i, 1] for i, t in enumerate(types) if t == "between"]

        ax.hist(within_deaths, bins=60, alpha=0.7, color=COL_WITHIN, label=f"Within-class ({len(within_deaths)})")
        ax.hist(between_deaths, bins=60, alpha=0.7, color=COL_BETWEEN, label=f"Between-class ({len(between_deaths)})")

        gap = gap_info["persistence_gap"]
        ax.axvline(gap_info["r_within_max"], color=COL_WITHIN, ls="--", lw=1.5, label=f"r_within_max={gap_info['r_within_max']:.1f}")
        ax.axvline(gap_info["r_between_first"], color=COL_BETWEEN, ls="--", lw=1.5, label=f"r_between_first={gap_info['r_between_first']:.1f}")

        ax.set_title(f"{name} — H₀ merge deaths {title_suffix}\nΔ = {gap:.1f}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Hamming distance (raw)")
        ax.set_ylabel("Count of merge events")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_persistence_diagrams_ripser(
    result_normal, result_reg10,
    dim: int,
    title_suffix: str,
    save_path: str,
):
    """Plot persistence diagrams from ripser output for dimension dim."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, result, name, col in [
        (axes[0], result_normal, "Normal", COL_NORMAL),
        (axes[1], result_reg10, "Reg10", COL_REG10),
    ]:
        if result is None or dim >= len(result["dgms"]):
            ax.text(0.5, 0.5, f"H{dim} not computed", transform=ax.transAxes, ha="center")
            ax.set_title(f"{name} — H{dim} {title_suffix}")
            continue

        dgm = result["dgms"][dim]
        finite_mask = np.isfinite(dgm[:, 1])
        dgm_finite = dgm[finite_mask]

        if len(dgm_finite) == 0:
            ax.text(0.5, 0.5, f"No finite H{dim} features", transform=ax.transAxes, ha="center")
        else:
            ax.scatter(dgm_finite[:, 0], dgm_finite[:, 1], s=8, alpha=0.5, c=col)
            max_val = np.max(dgm_finite[:, 1]) * 1.1
            ax.plot([0, max_val], [0, max_val], "k--", lw=0.8, alpha=0.5)

        ax.set_title(f"{name} — H{dim} persistence {title_suffix}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Birth")
        ax.set_ylabel("Death")
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_betti_curves(
    Z_normal, n_normal, Z_reg10, n_reg10,
    radii: np.ndarray,
    title_suffix: str,
    save_path: str,
):
    """Plot beta_0(r) curves for Normal and Reg10."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for Z, n_pts, name, col in [
        (Z_normal, n_normal, "Normal", COL_NORMAL),
        (Z_reg10, n_reg10, "Reg10", COL_REG10),
    ]:
        betti_0 = np.zeros(len(radii), dtype=int)
        for i, r in enumerate(radii):
            if r <= 0:
                betti_0[i] = n_pts
            else:
                clusters = fcluster(Z, t=r, criterion="distance")
                betti_0[i] = len(np.unique(clusters))
        ax.plot(radii, betti_0, label=f"{name} β₀(r)", color=col, lw=2)

    ax.set_xlabel("Hamming radius r", fontsize=11)
    ax.set_ylabel("β₀(r) = number of components", fontsize=11)
    ax.set_title(f"Betti-0 curves {title_suffix}", fontsize=12, fontweight="bold")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_bound_designs(
    results_by_r_normal: Dict[str, List[Dict]],
    results_by_r_reg10: Dict[str, List[Dict]],
    radii: np.ndarray,
    title_suffix: str,
    save_dir: str,
):
    """
    Plot code length, training error, KL bound, and combined bound for all 4 designs.
    """
    designs = ["D1_component_label", "D2_anchor_greedy", "D3_topology_guided", "D4_persistence_weighted"]
    design_labels = ["D1: Component-label", "D2: Anchor greedy", "D3: Topology-guided", "D4: Persistence-weighted"]
    design_colors = [COL_D1, COL_D2, COL_D3, COL_D4]

    for cond_name, results_by_r, cond_col in [
        ("Normal", results_by_r_normal, COL_NORMAL),
        ("Reg10", results_by_r_reg10, COL_REG10),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        for d_idx, (design, dlabel, dcol) in enumerate(zip(designs, design_labels, design_colors)):
            r_vals = []
            train_errors = []
            code_lengths = []
            kl_bounds = []
            hoeff_bounds = []

            for ri, r in enumerate(radii):
                if design in results_by_r and ri < len(results_by_r[design]):
                    res = results_by_r[design][ri]
                    r_vals.append(r)
                    train_errors.append(res["train_error"])
                    code_lengths.append(res["code_length_bits"])
                    kl_bounds.append(res["kl_bound"])
                    hoeff_bounds.append(res.get("hoeffding_bound", 1.0))

            if not r_vals:
                continue

            # Code length
            axes[0, 0].plot(r_vals, code_lengths, color=dcol, lw=1.8, label=dlabel)
            # Training error
            axes[0, 1].plot(r_vals, train_errors, color=dcol, lw=1.8, label=dlabel)
            # KL bound
            axes[1, 0].plot(r_vals, kl_bounds, color=dcol, lw=1.8, label=dlabel)
            # Hoeffding bound
            axes[1, 1].plot(r_vals, hoeff_bounds, color=dcol, lw=1.8, label=dlabel)

        axes[0, 0].set_ylabel("Code length (bits)")
        axes[0, 0].set_title(f"{cond_name}: Code Length L(r)")
        axes[0, 0].legend(fontsize=8)
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].set_ylabel("Training error")
        axes[0, 1].set_title(f"{cond_name}: Training Error")
        axes[0, 1].legend(fontsize=8)
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].set_ylabel("KL upper bound on test error")
        axes[1, 0].set_title(f"{cond_name}: KL Bound")
        axes[1, 0].set_xlabel("Hamming radius r")
        axes[1, 0].axhline(1.0, color="gray", ls=":", lw=0.8)
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].set_ylabel("Hoeffding bound on test error")
        axes[1, 1].set_title(f"{cond_name}: Hoeffding Bound")
        axes[1, 1].set_xlabel("Hamming radius r")
        axes[1, 1].axhline(1.0, color="gray", ls=":", lw=0.8)
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(True, alpha=0.3)

        fig.suptitle(f"Occam Bound Designs — {cond_name} {title_suffix}", fontsize=14, fontweight="bold", y=1.01)
        plt.tight_layout()
        path = f"{save_dir}/bounds_{cond_name.lower()}_{title_suffix.replace(' ', '_')}.png"
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {path}")


def plot_money_plot(
    results_normal: Dict[str, List[Dict]],
    results_reg10: Dict[str, List[Dict]],
    radii: np.ndarray,
    gap_normal: Dict,
    gap_reg10: Dict,
    title_suffix: str,
    save_path: str,
):
    """The combined money plot: KL bound vs r for all designs, Normal and Reg10 side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    designs = ["D1_component_label", "D2_anchor_greedy", "D3_topology_guided", "D4_persistence_weighted"]
    design_labels = ["D1: Component-label", "D2: Anchor greedy", "D3: Topology-guided", "D4: Persistence-weighted"]
    design_colors = [COL_D1, COL_D2, COL_D3, COL_D4]
    design_styles = ["-", "--", "-.", ":"]

    for ax, results_by_r, gap_info, cond_name in [
        (axes[0], results_normal, gap_normal, "Normal"),
        (axes[1], results_reg10, gap_reg10, "Reg10"),
    ]:
        for d_idx, (design, dlabel, dcol, dstyle) in enumerate(zip(designs, design_labels, design_colors, design_styles)):
            r_vals = []
            kl_bounds = []
            if design in results_by_r:
                for ri, r in enumerate(radii):
                    if ri < len(results_by_r[design]):
                        res = results_by_r[design][ri]
                        r_vals.append(r)
                        kl_bounds.append(res["kl_bound"])
            if r_vals:
                ax.plot(r_vals, kl_bounds, color=dcol, lw=2, ls=dstyle, label=dlabel)

        # Mark persistence gap
        gap = gap_info["persistence_gap"]
        if gap > 0:
            ax.axvspan(gap_info["r_within_max"], gap_info["r_between_first"],
                       alpha=0.1, color=COL_WITHIN, label=f"Persistence gap (Δ={gap:.0f})")

        ax.axhline(1.0, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("Hamming radius r", fontsize=11)
        ax.set_ylabel("KL upper bound on test error", fontsize=11)
        ax.set_title(f"{cond_name} {title_suffix}", fontsize=12, fontweight="bold")
        ax.set_ylim(-0.02, 1.05)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ──────────────────────────────────────────────────────────────────────
    # CONFIGURATION — edit these paths and parameters
    # ──────────────────────────────────────────────────────────────────────

    # Paths to trained model checkpoints
    NORMAL_CKPT = "/home/goring/path_gen_bound/FFNN_reg/results/results_bound/1603_relufalse.pt"     # <-- EDIT THIS
    REG10_CKPT = "/home/goring/path_gen_bound/FFNN_reg/results/results_bound/1603_relu.pt"       # <-- EDIT THIS

    # Dataset config (must match training)
    DATASET = "svhn"           # "svhn" or "mnist"
    DATA_ROOT = "./data"       # where torchvision stores data

    # Analysis parameters
    MAX_SAMPLES = 5000         # number of training points to analyse (subsample for speed)
    NUM_CLASSES = 10
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    BATCH_SIZE = 256

    # Radius grid for bound computation (raw Hamming distances)
    # Will be set automatically after inspecting the distance matrix range
    N_RADII = 60

    # Ripser parameters for H1 computation
    RIPSER_MAX_SAMPLES = 1500  # subsample for ripser (H1 is expensive)
    RIPSER_MAX_DIM = 1         # compute H0 and H1

    # Output directory
    OUTPUT_DIR = "topology_results"
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Design 2 parameters
    DESIGN2_MAX_ANCHORS = 300

    # ──────────────────────────────────────────────────────────────────────
    # LOAD MODELS
    # ──────────────────────────────────────────────────────────────────────

    device = torch.device(DEVICE)
    print(f"Device: {device}")

    print(f"\nLoading Normal model from {NORMAL_CKPT}...")
    model_normal, info_normal = load_model_from_checkpoint(NORMAL_CKPT, device)
    print(f"  Train acc: {info_normal['train_accuracy']:.4f}, Test acc: {info_normal['test_accuracy']:.4f}")

    print(f"\nLoading Reg10 model from {REG10_CKPT}...")
    model_reg10, info_reg10 = load_model_from_checkpoint(REG10_CKPT, device)
    print(f"  Train acc: {info_reg10['train_accuracy']:.4f}, Test acc: {info_reg10['test_accuracy']:.4f}")

    # ──────────────────────────────────────────────────────────────────────
    # LOAD DATASET
    # ──────────────────────────────────────────────────────────────────────

    print(f"\nLoading {DATASET} dataset...")
    tf = transforms.ToTensor()
    if DATASET == "mnist":
        train_ds = datasets.MNIST(root=DATA_ROOT, train=True, transform=tf, download=True)
    else:
        train_ds = datasets.SVHN(root=DATA_ROOT, split="train", transform=tf, download=True)

    # Subsample
    n_total = len(train_ds)
    if MAX_SAMPLES < n_total:
        rng = np.random.RandomState(42)
        indices = rng.choice(n_total, MAX_SAMPLES, replace=False)
        indices.sort()
        train_ds = Subset(train_ds, indices.tolist())
    print(f"  Using {len(train_ds)} training samples")

    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2,
                        pin_memory=(device.type == "cuda"))

    # ──────────────────────────────────────────────────────────────────────
    # EXTRACT GATE CODES
    # ──────────────────────────────────────────────────────────────────────

    for model, name in [(model_normal, "Normal"), (model_reg10, "Reg10")]:
        print(f"\nExtracting gate codes for {name}...")

    gates_full_n, gates_last_n, labels_n, logits_n = extract_gate_codes(model_normal, loader, device, MAX_SAMPLES)
    gates_full_r, gates_last_r, labels_r, logits_r = extract_gate_codes(model_reg10, loader, device, MAX_SAMPLES)

    print(f"  Normal: full={gates_full_n.shape}, last={gates_last_n.shape}")
    print(f"  Reg10:  full={gates_full_r.shape}, last={gates_last_r.shape}")

    # ──────────────────────────────────────────────────────────────────────
    # COMPUTE HAMMING DISTANCE MATRICES
    # ──────────────────────────────────────────────────────────────────────

    for gate_type, suffix in [("last", "last layer"), ("full", "full network")]:
        print(f"\n{'='*70}")
        print(f"  ANALYSIS: {suffix}")
        print(f"{'='*70}")

        if gate_type == "last":
            gates_n, gates_r = gates_last_n, gates_last_r
        else:
            gates_n, gates_r = gates_full_n, gates_full_r

        print(f"\nComputing Hamming distance matrices ({suffix})...")
        dist_n = compute_hamming_distance_matrix(gates_n)
        dist_r = compute_hamming_distance_matrix(gates_r)
        print(f"  Normal dist range: [{dist_n[dist_n > 0].min():.0f}, {dist_n.max():.0f}]")
        print(f"  Reg10  dist range: [{dist_r[dist_r > 0].min():.0f}, {dist_r.max():.0f}]")

        # Build radius grid
        max_dist = max(dist_n.max(), dist_r.max())
        radii = np.linspace(1, max_dist * 0.8, N_RADII).astype(float)
        radii = np.unique(np.round(radii).astype(int)).astype(float)
        print(f"  Radius grid: {len(radii)} values from {radii[0]:.0f} to {radii[-1]:.0f}")

        # ──────────────────────────────────────────────────────────────────
        # H0 PERSISTENCE (single-linkage)
        # ──────────────────────────────────────────────────────────────────

        print(f"\nComputing H0 persistence ({suffix})...")
        diag_h0_n, types_n, Z_n = compute_persistence_h0_from_linkage(dist_n, labels_n)
        diag_h0_r, types_r, Z_r = compute_persistence_h0_from_linkage(dist_r, labels_r)

        gap_n = compute_persistence_gap(diag_h0_n, types_n, labels_n, NUM_CLASSES)
        gap_r = compute_persistence_gap(diag_h0_r, types_r, labels_r, NUM_CLASSES)

        print(f"\n  Normal persistence gap:")
        print(f"    r_within_max    = {gap_n['r_within_max']:.1f}")
        print(f"    r_between_first = {gap_n['r_between_first']:.1f}")
        print(f"    Delta           = {gap_n['persistence_gap']:.1f}")
        print(f"    Within merges: {gap_n['n_within_merges']}, Between merges: {gap_n['n_between_merges']}")

        print(f"\n  Reg10 persistence gap:")
        print(f"    r_within_max    = {gap_r['r_within_max']:.1f}")
        print(f"    r_between_first = {gap_r['r_between_first']:.1f}")
        print(f"    Delta           = {gap_r['persistence_gap']:.1f}")
        print(f"    Within merges: {gap_r['n_within_merges']}, Between merges: {gap_r['n_between_merges']}")

        # Plot H0 persistence
        plot_persistence_diagrams_h0(
            diag_h0_n, types_n, gap_n,
            diag_h0_r, types_r, gap_r,
            title_suffix=f"({suffix})",
            save_path=f"{OUTPUT_DIR}/h0_persistence_{gate_type}.png",
        )

        # Plot Betti-0 curves
        plot_betti_curves(
            Z_n, len(labels_n), Z_r, len(labels_r),
            radii, title_suffix=f"({suffix})",
            save_path=f"{OUTPUT_DIR}/betti0_curves_{gate_type}.png",
        )

        # ──────────────────────────────────────────────────────────────────
        # H1 PERSISTENCE (ripser)
        # ──────────────────────────────────────────────────────────────────

        print(f"\nComputing H1 persistence via ripser ({suffix})...")
        rip_n = try_ripser_persistence(dist_n, max_dim=RIPSER_MAX_DIM, max_samples=RIPSER_MAX_SAMPLES)
        rip_r = try_ripser_persistence(dist_r, max_dim=RIPSER_MAX_DIM, max_samples=RIPSER_MAX_SAMPLES)

        if rip_n is None:
            print("  WARNING: ripser not installed. Skipping H1. Install with: pip install ripser")
        else:
            for dim in range(RIPSER_MAX_DIM + 1):
                plot_persistence_diagrams_ripser(
                    rip_n, rip_r, dim=dim,
                    title_suffix=f"({suffix})",
                    save_path=f"{OUTPUT_DIR}/ripser_h{dim}_{gate_type}.png",
                )

        # ──────────────────────────────────────────────────────────────────
        # BOUND COMPUTATION FOR ALL 4 DESIGNS
        # ──────────────────────────────────────────────────────────────────

        print(f"\nComputing bounds for all 4 designs across {len(radii)} radii ({suffix})...")

        for cond_name, gates, labels, dist_mat, Z_mat, gap_info in [
            ("Normal", gates_n, labels_n, dist_n, Z_n, gap_n),
            ("Reg10", gates_r, labels_r, dist_r, Z_r, gap_r),
        ]:
            print(f"\n  Condition: {cond_name}")
            results_by_design: Dict[str, List[Dict]] = {
                "D1_component_label": [],
                "D2_anchor_greedy": [],
                "D3_topology_guided": [],
                "D4_persistence_weighted": [],
            }

            n_pts = len(labels)
            best_bounds = {d: (1.0, -1) for d in results_by_design}

            for ri, r in enumerate(radii):
                if ri % 10 == 0:
                    print(f"    r={r:.0f} ({ri+1}/{len(radii)})...")

                # Get H0 components at this radius
                clusters = get_components_at_radius(Z_mat, n_pts, r)

                # Design 1
                res1 = evaluate_design1_component_label(
                    clusters, labels, NUM_CLASSES, n_radii_searched=len(radii))
                results_by_design["D1_component_label"].append(res1)

                # Design 2 (expensive — run on a sparser grid)
                if ri % 5 == 0:
                    res2 = evaluate_design2_anchor_greedy(
                        gates, labels, dist_mat, r, NUM_CLASSES,
                        max_anchors=DESIGN2_MAX_ANCHORS, n_radii_searched=len(radii))
                    results_by_design["D2_anchor_greedy"].append(res2)
                else:
                    # Interpolate: use previous result
                    if results_by_design["D2_anchor_greedy"]:
                        results_by_design["D2_anchor_greedy"].append(results_by_design["D2_anchor_greedy"][-1])
                    else:
                        results_by_design["D2_anchor_greedy"].append({
                            "design": "D2_anchor_greedy", "train_error": 1.0,
                            "code_length_bits": 0, "M": 0, "kl_bound": 1.0,
                            "hoeffding_bound": 1.0, "budget": 0})

                # Design 3
                res3 = evaluate_design3_topology_guided(
                    clusters, gates, labels, dist_mat, r, NUM_CLASSES,
                    n_radii_searched=len(radii))
                results_by_design["D3_topology_guided"].append(res3)

                # Design 4
                res4 = evaluate_design4_persistence_weighted(
                    clusters, labels, dist_mat, r, NUM_CLASSES,
                    n_radii_searched=len(radii))
                results_by_design["D4_persistence_weighted"].append(res4)

                # Track best bounds
                for dname, res in [("D1_component_label", res1),
                                   ("D3_topology_guided", res3),
                                   ("D4_persistence_weighted", res4)]:
                    if res["kl_bound"] < best_bounds[dname][0]:
                        best_bounds[dname] = (res["kl_bound"], r)

                if ri % 5 == 0:
                    b2 = results_by_design["D2_anchor_greedy"][-1]["kl_bound"]
                    if b2 < best_bounds["D2_anchor_greedy"][0]:
                        best_bounds["D2_anchor_greedy"] = (b2, r)

            # Print best bounds
            print(f"\n    Best KL bounds for {cond_name}:")
            for dname in results_by_design:
                b, r_best = best_bounds[dname]
                print(f"      {dname}: bound={b:.4f} at r={r_best:.0f}")

            # Save results
            save_tag = f"{cond_name.lower()}_{gate_type}"
            np.savez(
                f"{OUTPUT_DIR}/results_{save_tag}.npz",
                radii=radii,
                **{f"{d}_kl": np.array([r["kl_bound"] for r in results_by_design[d]]) for d in results_by_design},
                **{f"{d}_err": np.array([r["train_error"] for r in results_by_design[d]]) for d in results_by_design},
                **{f"{d}_bits": np.array([r["code_length_bits"] for r in results_by_design[d]]) for d in results_by_design},
            )

            # Store for plotting
            if cond_name == "Normal":
                results_normal_all = results_by_design
                gap_normal_plot = gap_info
            else:
                results_reg10_all = results_by_design
                gap_reg10_plot = gap_info

        # ──────────────────────────────────────────────────────────────────
        # PLOT BOUND DESIGNS
        # ──────────────────────────────────────────────────────────────────

        print(f"\nPlotting bound designs ({suffix})...")

        plot_bound_designs(
            results_normal_all, results_reg10_all, radii,
            title_suffix=f"({suffix})",
            save_dir=OUTPUT_DIR,
        )

        plot_money_plot(
            results_normal_all, results_reg10_all, radii,
            gap_normal_plot, gap_reg10_plot,
            title_suffix=f"({suffix})",
            save_path=f"{OUTPUT_DIR}/money_plot_{gate_type}.png",
        )

    # ──────────────────────────────────────────────────────────────────────
    # SUMMARY
    # ──────────────────────────────────────────────────────────────────────

    print(f"\n{'='*70}")
    print("DONE. All results saved to:", OUTPUT_DIR)
    print(f"{'='*70}")


if __name__ == "__main__":
    main()