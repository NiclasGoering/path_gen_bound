# Discovery Note

This note records the repository discovery that was completed before implementing the effective-voter analysis pipeline.

## Checkpoints Found

- Source directory:
  `/home/goring/path_gen_bound/paper2_randomexp/gate_stab/outputs_silusvhn2/model_checkpoints`
- Checkpoint naming convention:
  `d{depth:02d}_w{width:04d}.pt`
- Available sweep discovered on disk:
  - Depths: `1..12`
  - Widths broadly present: `4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048`
  - Extra wide checkpoint present: `d10_w4096.pt`
- Example inspected checkpoint schema:
  top-level dict with fields including
  `depth`, `width`, `activation`, `dataset`, `input_dim`, `num_classes`,
  `train_acc`, `test_acc`, and `model_state_dict`.

## Existing Utilities Reused

### Model reconstruction and per-layer analysis

- `FFNN_reg/models_analysis.py`
  - `AnalysisFFNN`
  - `forward_with_analysis()`
  - `LayerAnalysisArtifacts`
  - `signed_sign()`
  - `apply_activation()`

This is the main analysis abstraction reused for:
- hidden activations
- preactivations
- sign / signed-gate extraction
- magnitudes

### Existing SVHN checkpoint-grid and routing-gap analysis

- `paper2_randomexp/omega/run_crossing_profiles.py`

Reused conventions:
- SVHN normalization:
  - mean `(0.4377, 0.4438, 0.4728)`
  - std `(0.1980, 0.2010, 0.1970)`
- checkpoint-grid traversal
- stratified subset construction
- input-space distance binning
- normalized routing-gap definitions (`Omega_same`, `Omega_diff`, `Delta_Omega`)

### Existing exact chunked kNN machinery

- `FFNN_reg/analyze_sign_geometry.py`
  - chunked exact kNN backend structure
  - feature extraction pattern for hidden-layer bundles
- `paper2_randomexp/gate_stab/run.py`
  - packed exact sign-kNN / Hamming implementation pattern
  - same SVHN preprocessing family as the checkpoint source

## Loading Conventions Confirmed

- The `outputs_silusvhn2` training script normalizes SVHN inputs before inference.
- For SiLU models, sign-code extraction in prior work uses the sign of hidden / preactivation states, which is sign-preserving for SiLU.
- Prior routing-gap code uses last-layer sign codes and all-layer concatenated sign codes.

## Design Implications

- Last-hidden-layer voter decomposition can be implemented exactly from the output-layer weights and hidden magnitudes.
- All-layer voter decomposition is not architecturally exact in the same way, so the new pipeline uses a documented residual-preserving first-order surrogate there.
- Routing geometry, kNN, and purity analyses can be implemented consistently for both last-layer and all-layer codes.

