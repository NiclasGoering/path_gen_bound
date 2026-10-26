#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd /mnt/extraspace/goringn/resnet_atlas_20261026/source
/mnt/users/goringn/miniconda3/envs/env_lowdim/bin/python -u validate_export.py --data /mnt/extraspace/goringn/resnet_atlas_20261026/web/data --cache /mnt/extraspace/goringn/resnet_atlas_20261026/cache
/mnt/users/goringn/miniconda3/envs/env_lowdim/bin/python -u build_slices.py --checkpoint cifar10_resnet_k64_v2.pt --data-archive /mnt/extraspace/goringn/signcode_frame_entropy_20261023/data/cifar-10-python.tar.gz --manifest /mnt/extraspace/goringn/resnet_atlas_20261026/web/data/manifest.json --output /mnt/extraspace/goringn/resnet_atlas_20261026/web/data --device cuda --bases 4 --grid 41 --batch-size 64 --candidates 8
