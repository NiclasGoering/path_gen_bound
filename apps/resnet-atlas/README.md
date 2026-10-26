# ResNet Sign Atlas

A browser atlas of a frozen, real CIFAR-10 ResNet with base width 64. It links an image's complete gate trace with layerwise sign-code maps, individual spatial gates, joint-code partitions, natural examples, residual contributions, and explicit input-plane geometry.

## What is measured

- The existing `figures/fig_rep/cifar10_resnet_k64_v2.pt` checkpoint: 11,173,962 parameters; historical full-test accuracy 92.65%.
- All 17 ReLU application sites: stem, then internal and post-residual-add sites in 8 BasicBlocks. Every image has 557,056 spatial gates. Channel summaries never replace the underlying spatial bits.
- A deterministic class-balanced bank of 1,000 official-test images, chosen without using predictions. Its displayed accuracy is measured on that bank and differs from full-test accuracy.
- Every image's exact spatial sign at every site, plus pooled signed/absolute magnitudes and branch/skip summaries. Full spatial magnitudes are exported as approximate int8 views for 20 explicitly identified examples; raw float16 arrays remain in scratch. Exact signs come independently from float32 inference.
- Each layer's 2D map is PCA of its complete binary spatial code, equivalently classical MDS of square-root Hamming distance. Maps are Procrustes-aligned using image identities without labels. Five-neighbor class purity is measured in the full spatial sign code, not in the projection. It is a descriptive statistic, not held-out classifier performance.
- Selected gates partition the displayed images using their genuine ON/OFF bits. Optional nearest-sample colored regions are a map reading aid: they are not projected neural hyperplanes or exact activation cells.
- Explicit affine input planes offer separately computed local activation-cell polygons and sampled nonlinear gate boundaries. Exactness applies within numerical tolerance to the declared local region; grid contours are sampled approximations. Mathematical inputs are not clipped; displayed previews may be clipped to display colors.

This first version inspects the original network. It does not claim autonomous sign sufficiency, semantic completeness, or monotone improvement with depth. The data retains model, image, site, channel, row/column, residual, and provenance identities for subsequent closure and multi-model experiments.

## Build the data

Requires Python 3, PyTorch, NumPy and Pillow. No teacher training or data downloads occur.

```bash
python python/export_atlas.py \
  --checkpoint /path/to/cifar10_resnet_k64_v2.pt \
  --data-archive /path/to/cifar-10-python.tar.gz \
  --output /mi/share/scratch/goring/path_gen_bound/resnet_atlas_20261026/data \
  --cache /mi/share/scratch/goring/path_gen_bound/resnet_atlas_20261026/raw \
  --device cuda --bank-per-class 100
```

All bulk data and raw caches belong in shared scratch; no model/checkpoint/data files are committed here.

```bash
python python/build_slices.py \
  --checkpoint /path/to/cifar10_resnet_k64_v2.pt \
  --data-archive /path/to/cifar-10-python.tar.gz \
  --manifest /path/to/data/manifest.json \
  --output /path/to/data --device cuda --bases 4 --grid 41
```

See each script's `--help` for exact current options.

## Run the viewer

The viewer is buildless HTML/CSS/JavaScript, with no remote libraries or npm dependencies. Serve `site/dist/` over HTTP with a data directory alongside `index.html`. A local symlink into shared scratch keeps bulk assets outside the source checkout.

```bash
python -m http.server 8000 --directory site/dist
```

Open `http://localhost:8000`.

Compressed data files use browser-native gzip decompression. A current Chrome, Firefox or Safari is required. The source is portable; private Sites hosting is configured separately.

## Data contract

`data/manifest.json` is versioned `resnet-sign-atlas/1` and holds provenance, image identities, sprite layout, coordinate maps, layer shapes, nearest neighbors and asset URLs. Each layer's gzip-compressed binary sign file is feature-major: gate index `(channel*H + row)*W + column`, then packed image bits in little-bit order. Byte offset `gate*ceil(N/8)+(image>>3)` and bit `(image&7)` recover any exact sign.

`channels/*.json.gz` hold pooled per-image/channel traces and gate frequencies. `details/*.json.gz` hold explicitly covered approximate spatial magnitudes. `slices.json` and its declared coefficient assets describe actual affine input planes. New datasets/checkpoints and future autonomous-sign predictions can be added alongside the original traces without changing these unit identities.

## Verification and publication

The GPU export and slice jobs are recorded in `qa/precompute_results.json`. `qa/browser_results.json` records real-data browser checks. Run `python python/validate_export.py --data /path/to/data --cache /path/to/raw` to audit all exported spatial bits, summary identities, nearest-neighbor distances, and detail coverage. Run `node qa/browser.mjs` against a local preview server for browser QA.

`site/data-assets.json` pins every precomputed web asset by SHA-256 and byte count. `site/stage_data.py` verifies these hashes before copying assets into a deployment. The deployment includes those pinned assets; GitHub source excludes the bulk data and model checkpoint.

## Structure-first overview

The default view starts at the final gate site and surfaces organization before individual units. `python/structure_atlas.py` discovers channel response families and short exact-gate decision trees from the existing bank. A fixed class-balanced 500/500 discovery/confirmation split controls fitting: family definitions and rankings use discovery images, and displayed validation outcomes use confirmation labels. Three class contrasts are fixed in advance. Trees are interpretable readouts of the sign code; they are not the ResNet's residual computation graph. Families are groups of similar responses rather than established semantic concepts.

Each layer has a label-free t-SNE view of complete-code square-root Hamming distances, alongside the original PCA and shared image coordinates. The visualization uses all bank images without labels (transductive). `python/validate_structure.py --data /path/to/data --enrich` independently checks family responses against original spatial bits, complete channel membership, exact tree leaf cells, discovery gains, confirmation predictions, detector accuracies, and response correspondences. It also computes how many of each image's five original-code neighbors survive in each 2D map. Gaps and cluster areas are not physical input geometry.

```bash
python python/structure_atlas.py --data /path/to/data --cache /path/to/raw \
  --output /path/to/data/structure.json.gz --device cuda
python python/validate_structure.py --data /path/to/data --enrich
node qa/structure_browser.mjs
```

Family cards include higher- and lower-response natural examples. A fixed image cohort can stay highlighted while depth changes. Response-family links compare the same confirmation images across five major stages; those links represent association, not causal wiring.
