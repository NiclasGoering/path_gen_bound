# Effective Voter Summary

## 1. What Was Computed

- Per-model sign-code extraction for last-hidden-layer codes and all-layer concatenated codes.
- Last-layer exact gate-only voter strengths from output-layer weights and hidden activations.
- All-layer residual-preserving first-order surrogate voter strengths from class-logit gradients times hidden activations.
- Effective voter counts, Lorenz curves, truncation curves, weighted/unweighted sign-kNN, routing-gap profiles, and local routing purity.

## 2. Definitions Used

- Relevant class pairs defaulted to `true_vs_strongest_wrong`.
- The primary importance metric for ranking and weighting was `mean_abs`; both `mean_abs` and `rms` were saved.
- Last-layer voter decomposition is exact for these FFNN checkpoints.
- All-layer voter decomposition is a documented surrogate: class-specific hidden contributions are defined by gradient-times-activation, then a residual term is added so the full surrogate recovers the original logits before truncation.
- Routing gaps report both normalized Hamming quantities (`Omega_same`, `Omega_diff`, `Delta_Omega`) and unnormalized bit-count quantities (`B_same`, `B_diff`, `Delta_B`).

## 3. Which Models Were Analyzed

- Checkpoint source: `/home/goring/path_gen_bound/paper2_randomexp/gate_stab/outputs_silusvhn2/model_checkpoints`
- Models discovered: `1`
- Models successfully analyzed in this run: `1`
- Depths analyzed: `[2]`
- Widths analyzed: `[32]`

## 4. Main Empirical Findings

- Across the analyzed grid, the last-layer participation-ratio fraction D_eff/D moved from 0.672 at width 32 to 0.672 at width 32.
- Weighted sign-kNN changed accuracy by -0.0500 on average for last-layer codes and -0.1000 for all-layer codes.
- To stay within 1 percentage point of the full truncation-reference accuracy, the median kept fraction was 0.906 for the last-layer voter ranking.
- For the all-layer surrogate ranking, the median kept fraction within the same 1-point tolerance was 1.000.
- The median last-layer routing gap at r_med was Delta_Omega=0.0677 and Delta_B=2.17, so the normalized and unnormalized views can be checked side by side rather than conflated.

## 5. Caveats / Limitations

- Last-layer voter metrics are exact for this architecture, but all-layer voter metrics are surrogate quantities and should not be overinterpreted as unique causal decompositions.
- For feasibility, the geometry, importance, kNN, and truncation analyses use fixed stratified subsets rather than the entire train/test sets by default.
- Weighted sign-kNN weights are derived from the training-side voter-importance estimate, so changes in that estimate can move the weighted and unweighted comparisons together.
- Missing or failed checkpoints are excluded rather than imputed.

## 6. Does Effective Voter Count Explain Why More Sign Bits Do Not Overfit?

The analyses in this run can test whether raw code dimension grows faster than the importance-concentrated voter count, whether low-ranked voters can be removed with limited accuracy loss, and whether weighting sign distances only modestly changes local semantic structure. That combination would support the effective-voter hypothesis, but the conclusion should remain conditional on the surrogate choices and the analyzed checkpoint subset.

## Output Paths

- Tables: `/home/goring/path_gen_bound/analysis/effective_voters_smoke/tables`
- Figures: `/home/goring/path_gen_bound/analysis/effective_voters_smoke/figures`
- Per-model results: `/home/goring/path_gen_bound/analysis/effective_voters_smoke/per_model`
- Summary artifacts: `/home/goring/path_gen_bound/analysis/effective_voters_smoke/summaries`
