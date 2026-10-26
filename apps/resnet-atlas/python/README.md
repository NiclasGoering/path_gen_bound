# Real ResNet atlas data pipeline

`model.py` defines the existing CIFAR SmallResNet in `figures/fig_rep/atlas.py` without the plotting script's side effects. The width-64 checkpoint loads with strict key matching. An independent two-image local audit verified bit-for-bit agreement with the original model and its logits, all 17 ReLU sites, 557,056 spatial gate applications per image, and all eight residual branch-plus-identity decompositions.

```bash
python export_atlas.py \
  --checkpoint /path/to/cifar10_resnet_k64_v2.pt \
  --data-archive /path/to/cifar-10-python.tar.gz \
  --output /path/to/web/data \
  --cache /mnt/extraspace/goringn/resnet_atlas_20261026/raw \
  --device cuda --bank-per-class 100 --exemplars-per-class 2

python validate_export.py --data /path/to/web/data --cache /path/to/raw
```

The checkpoint and archive are read without modification. No teachers are trained and no datasets are downloaded. The bank is a deterministic, class-balanced sample from the official test set. Descriptive measurements from this bank do not constitute a separately fitted classifier's test performance.

## Complete sign data

All 17 ReLU sites are retained: stem, internal branch ReLU and post-add ReLU at each of eight BasicBlocks. A spatial unit is `(site, channel, y, x)`. Exact signs use `z > 0`; zero is OFF. Each site's binary file is feature-major, with image bits packed little-endian. For gate `g` and bank image `i`, access byte `g * ceil(N/8) + floor(i/8)` and bit `i % 8`. Gate flattening order is `(C,H,W)`.

Signs are packed directly from float32 inference, independently of float16 raw caches and int8 detail visualizations. Float16 underflow and quantized zeros therefore do not change the binary record.

## Numerical coverage

The raw cache retains float16 preactivations for all bank images and all gates. The viewer receives complete spatial signs and per-image, per-channel means for all bank images. Twenty fixed class-balanced bank examples additionally include all spatial preactivations as signed int8 values with a per-image, per-site scale. Those spatial values are approximate; their exact signs always come from the bit files.

`channels_url` returns arrays `[image][channel]` named `signed_mean`, `abs_mean`, `on_fraction`, and `positive_mean`, plus aggregate `channel_on_rate`, `gate_on_rate`, and representative gate indices. Output sites also include `branch_mean`, `skip_mean`, `branch_rms`, and `skip_rms`. The signed mean of branch plus skip matches the site's signed preactivation mean; the actual ReLU output is represented by positive mean.

## Image maps

The 2D coordinates are PCA of each complete spatial binary sign vector. Equivalently, they are classical MDS of the square root of full-code Hamming distance. Pairwise Hamming distances and nearest neighbors use every spatial bit at that site, not channel-majority summaries or fitted semantic labels. Successive maps are aligned by orthogonal Procrustes on matching image IDs and isotropically rescaled; labels do not enter the embedding or alignment. The manifest retains the explained variance in two coordinates.

The 5NN metric is leave-one-image-out class-label purity within the bank using full high-dimensional Hamming distances. It is descriptive geography, not classifier test accuracy. Apparent geometric divisions in the 2D projection do not establish input-space hyperplanes or full activation-region geometry.

## Web format

`manifest.json` is ordinary JSON. Sign files, channel JSON and exemplar-detail JSON are gzip-compressed (`.bin.gz` and `.json.gz`) with URLs and compression metadata in the manifest. The browser decompresses them using `DecompressionStream('gzip')`. The lossless `images.png` sprite uses 32×32 image tiles in manifest image order.

Full numerical caches belong on Hydra scratch or `/mi/share/scratch/goring`, not in the source repository or the published viewer. The schema leaves the model identity and per-site measurements explicit, so wider checkpoints, additional image banks, autonomous reconstructions, and separate exact-slice datasets can be added later.
