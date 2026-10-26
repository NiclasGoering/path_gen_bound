#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd /mnt/extraspace/goringn/resnet_atlas_20261026/source
/mnt/users/goringn/miniconda3/envs/env_lowdim/bin/python -u export_atlas.py --checkpoint cifar10_resnet_k64_v2.pt --data-archive /mnt/extraspace/goringn/signcode_frame_entropy_20261023/data/cifar-10-python.tar.gz --output /mnt/extraspace/goringn/resnet_atlas_20261026/web/data --cache /mnt/extraspace/goringn/resnet_atlas_20261026/cache --device cuda --bank-per-class 100 --exemplars-per-class 2 --batch-size 64
