# SVHN Sign-Code Theory Experiments

Execution order:

1. `python train.py`
2. `python extract.py`
3. `python experiment1_decoders.py`
4. `python experiment2_evidence.py`
5. `python experiment3_cvm.py`
6. `python experiment4_tightness.py`
7. `python experiment5_flatness.py`
8. `python summarize.py`

Multi-GPU launcher:

- `python launch_3gpu.py`
- `python launch_3gpu.py --gpus 0,1,2`
- `python launch_3gpu.py --stages train,extract,experiment1_decoders`

Sharding notes:

- The launcher spreads `(L, D)` configs across the listed GPUs with greedy load balancing.
- Each worker gets a config shard through `SIGN_CODE_CONFIGS`.
- Worker logs are written under `results/launcher_logs/`.
- `summarize.py` runs once after the sharded stages complete.

Files:

- `utils.py`: shared model, extraction, decoder, plotting, and statistics helpers.
- `train.py`: trains the full `(L, D)` grid and saves best checkpoints.
- `extract.py`: extracts sign/magnitude bundles for train and test splits.
- `experiment1_decoders.py`: plain gate-kNN, Naive Bayes, logistic regression, MI-weighted kNN.
- `experiment2_evidence.py`: additive evidence, participation ratio, Chernoff summaries, held-out NLL.
- `experiment3_cvm.py`: CV(m), magnitude replacement, gate-domination ratio.
- `experiment4_tightness.py`: eta scaling, nearest-neighbor tightness, route Jacobian norms.
- `experiment5_flatness.py`: last-layer Hessian statistics, MI ablations, perturbation volume.
- `summarize.py`: master figure, summary table, and theory scorecard.

Outputs:

- `checkpoints/`
- `codes/`
- `results/`
- `plots/`

Expected packages:

- `torch`
- `torchvision`
- `numpy`
- `scipy`
- `scikit-learn`
- `matplotlib`
- `seaborn` (optional; heatmaps fall back to matplotlib)

Notes:

- Large-code extraction automatically falls back to a consistent 20k stratified train subset.
- kNN-style analyses cap the train reference bank at 10k samples when needed.
