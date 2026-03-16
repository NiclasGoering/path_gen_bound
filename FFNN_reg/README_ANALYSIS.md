# FFNN Sign Geometry Analysis

This analysis stack loads `.pt` checkpoints saved by `train_reg.py`, reconstructs the MLP exactly from `model_config`, extracts hidden-layer gate/magnitude features, runs kNN probes, and evaluates two hidden-state interventions.

## Files

- `analyze_sign_geometry.py`: YAML-driven entrypoint.
- `models_analysis.py`: model reconstruction and intervention-aware forwards.
- `analysis.yaml`: default analysis configuration.

## Checkpoint assumptions

Expected checkpoint keys:

- `model_state`
- `model_config.input_dim`
- `model_config.hidden_dim`
- `model_config.depth`
- `model_config.num_classes`
- `model_config.activation` in `relu`, `silu`, `swish`, `tanh`, `gaussian`

Older checkpoints may omit `model_config.activation`; the analysis code defaults those to `relu`.

Optional keys used when present:

- `config.dataset`
- `config.data_root`
- `split_indices_path`

If `split_indices_path` exists and points to a valid JSON artifact from training, the analysis loader applies those saved indices before any extra `--train-subset` or `--test-subset` sampling.

## Features

For each hidden layer:

- ReLU:
  - gate feature: `(z > 0)` in `{0,1}`
  - signed gate for intervention: `{0,1}`
  - magnitude: `relu(z)`
- SiLU / tanh:
  - gate feature: `(h > 0)` in `{0,1}`
  - signed gate for intervention: `sign(h)` in `{-1,+1}`, with exact zeros mapped to `+1`
  - magnitude: `abs(h)`

The script also builds concatenated `gate_total` and `mag_total` vectors across all hidden layers.

## Intervention semantics

- `run_mean_mag`: uses a clean cached forward pass and reuses the clean per-layer gate/sign code when replacing magnitudes by the global scalar `mu`.
- In the current implementation, that all-layer overwrite is mathematically equivalent to clamping the final clean hidden code to constant amplitude before the classifier.
- `run_gate_flip`: is a propagating intervention. Flipped hidden states are fed forward, so downstream routing can change.
- For ReLU gate flip, the carrier magnitude is `abs(z)` so off-to-on flips are real edits rather than no-ops.
- `run_mag_flip`: replaces an `alpha` fraction of clean hidden magnitudes by the global mean `mu` while keeping the clean sign/gate code fixed.

## Outputs

Under `--outdir` the tool writes:

- `summary_all_checkpoints.csv`
- `summary_all_checkpoints.json`
- `gate_flip_all_checkpoints.json` if `--run-gate-flip`
- `gate_flip_all_checkpoints.csv` if `--run-gate-flip`
- `gate_flip_all_checkpoints.png` if `--run-gate-flip`
- `gate_flip_all_checkpoints_panel.png` if `--run-gate-flip`
- `mag_flip_all_checkpoints.json` if `--run-mag-flip`
- `mag_flip_all_checkpoints.csv` if `--run-mag-flip`
- `mag_flip_all_checkpoints.png` if `--run-mag-flip`
- `mag_flip_all_checkpoints_panel.png` if `--run-mag-flip`

For each checkpoint stem:

- `knn_results.json`
- `knn_results.csv`
- `knn_barplot.png`
- `gate_flip_results.json` if `--run-gate-flip`
- `gate_flip_results.csv` if `--run-gate-flip`
- `gate_flip_plot.png` if `--run-gate-flip`
- `mean_mag_results.json` if `--run-mean-mag`
- `mean_mag_barplot.png` if `--run-mean-mag`
- `mag_flip_results.json` if `--run-mag-flip`
- `mag_flip_results.csv` if `--run-mag-flip`
- `mag_flip_plot.png` if `--run-mag-flip`

## Usage

```bash
python analyze_sign_geometry.py
```

By default the script reads `FFNN_reg/analysis.yaml`.

You can also pass a different YAML file path:

```bash
python analyze_sign_geometry.py /path/to/custom_analysis.yaml
```

Example config:

```yaml
checkpoints:
  - name: relu
    path: /home/goring/path_gen_bound/FFNN_reg/results/results_relu/model_a.pt
  - name: silu
    path: /home/goring/path_gen_bound/FFNN_reg/results/results_silu/model_b.pt
  - name: tanh
    path: /home/goring/path_gen_bound/FFNN_reg/results/results_tanh/1103_train_reg_results_model2.pt

outdir: /home/goring/path_gen_bound/FFNN_reg/analysis_out
dataset: null
data_root: /home/goring/path_gen_bound/data

batch_size: 256
num_workers: 4
device: cuda
seed: 42

train_subset: null
test_subset: null
stratified_subsets: true

run_knn: true
knn_k: 25
knn_n_jobs: -1
knn_backend: torch_exact
knn_test_chunk_size: 1024
knn_train_block_size: 8192
knn_use_fp16_for_distance: false
knn_backend_fallback_order: [torch_exact, faiss, sklearn]
knn_metric_gate: hamming
knn_metric_mag: euclidean
standardize_mag: false

run_gate_flip: true
flip_probs: [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
flip_layers: all
flip_trials: 5

run_mean_mag: true
mean_mag_split: train
mean_mag_subset: null

run_mag_flip: true
mag_flip_probs: [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
mag_flip_trials: 5
```

## Notes

- `torchvision` is required at runtime for MNIST/SVHN loading.
- `scikit-learn` is required for kNN probing.
- `faiss` is optional; if installed, the analysis can use it as a Euclidean kNN backend for magnitude features.
- `matplotlib` is required for plot generation.
- Magnitude features can be standardized with `standardize_mag: true`; train-split statistics are reused for the test transform.
- Relative paths in `analysis.yaml` are resolved relative to the YAML file itself.
- Scalar summary files report evaluation metrics on the analysis loaders, which may be subsets if `train_subset` or `test_subset` is set.
- The default exact kNN path is the chunked `torch_exact` backend; unsupported metric/backend combinations fall back according to `knn_backend_fallback_order`.
