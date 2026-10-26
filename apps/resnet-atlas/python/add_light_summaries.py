#!/usr/bin/env python3
"""Add exact per-image ON fractions to a completed atlas manifest.

Reads only packed raw sign caches (or exported gzip bit files as a fallback),
never the much larger per-channel JSON. Does not change geometry or signs.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True,type=Path)
    ap.add_argument('--cache',type=Path)
    args=ap.parse_args()
    path=args.data/'manifest.json'
    manifest=json.loads(path.read_text())
    n=len(manifest['images'])
    popcount=np.array([int(i).bit_count() for i in range(256)],dtype=np.uint8)
    for layer in manifest['layers']:
        f=math.prod(layer['shape'])
        rawpath=args.cache/(layer['id']+'.bits.npy') if args.cache else None
        if rawpath is not None and rawpath.exists():
            packed=np.load(rawpath,mmap_mode='r')
            assert packed.shape==(n,(f+7)//8)
            counts=popcount[packed].sum(1,dtype=np.int64)
        else:
            payload=(args.data/layer['bits']['url']).read_bytes()
            if layer['bits'].get('compression')=='gzip' or layer['bits']['url'].endswith('.gz'):
                payload=gzip.decompress(payload)
            packed=np.frombuffer(payload,dtype=np.uint8).reshape(f,(n+7)//8)
            counts=np.zeros(n,dtype=np.int64)
            for bit in range(8):
                subset=(packed[:, :((n-bit+7)//8)] >> bit)&1
                counts[bit:n:8]=subset.sum(0,dtype=np.int64)
        fractions=counts/f
        assert len(fractions)==n and np.all((fractions>=0)&(fractions<=1))
        assert abs(float(fractions.mean())-layer['mean_on'])<1e-6
        layer['image_on_fraction']=fractions.round(6).tolist()
        print('Added',layer['id'],n,'exact per-image ON fractions',flush=True)
    path.write_text(json.dumps(manifest,separators=(',',':'),allow_nan=False)+'\n')
    if args.cache and (args.cache/'manifest.json').exists():
        (args.cache/'manifest.json').write_text(path.read_text())
    print('DONE',path)

if __name__=='__main__':main()
