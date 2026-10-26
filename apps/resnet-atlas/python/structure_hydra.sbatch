#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd /mnt/extraspace/goringn/resnet_atlas_20261026/source
/mnt/users/goringn/miniconda3/envs/env_lowdim/bin/python -u structure_atlas.py --data /mnt/extraspace/goringn/resnet_atlas_20261026/web/data --cache /mnt/extraspace/goringn/resnet_atlas_20261026/cache --output /mnt/extraspace/goringn/resnet_atlas_20261026/web/data/structure.json.gz --device cuda --threads 4 --tsne-iterations 750
