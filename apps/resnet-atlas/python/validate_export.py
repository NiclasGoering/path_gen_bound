#!/usr/bin/env python3
"""Audit generated web assets against their exact raw cache.

This reads all exported sign bits, checks bit-order/layout, independently checks
nearest-neighbor distances for selected image rows, and audits detail coverage.
"""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np


def load_json(path):
    data=Path(path).read_bytes()
    if str(path).endswith('.gz'):data=gzip.decompress(data)
    return json.loads(data)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True,type=Path)
    ap.add_argument('--cache',type=Path)
    args=ap.parse_args()
    d=load_json(args.data/'manifest.json')
    n=len(d['images']);labels=np.array([i['label'] for i in d['images']])
    assert len(d['layers'])==17
    assert sum(np.prod(layer['shape']) for layer in d['layers'])==557056
    assert len({i['id'] for i in d['images']})==n
    assert len(d['input_coords'])==n and np.isfinite(d['input_coords']).all()
    cached_details={i for i,v in enumerate(d['images']) if v['detail_url']}
    assert cached_details==set(d['trace_coverage']['spatial_magnitude_indices'])
    assert len(cached_details)==d['trace_coverage']['spatial_magnitude_images']
    exemplar_details={i:load_json(args.data/d['images'][i]['detail_url']) for i in cached_details}
    if args.cache:
        indices=np.load(args.cache/'test_indices.npy')
        assert indices.tolist()==[im['id'] for im in d['images']]
    for layer in d['layers']:
        f=int(np.prod(layer['shape']));stride=(n+7)//8
        assert layer['bits']['bytes_per_gate']==stride
        payload=gzip.decompress((args.data/layer['bits']['url']).read_bytes())
        packed=np.frombuffer(payload,dtype=np.uint8).reshape(f,stride)
        bits=np.unpackbits(packed,axis=1,bitorder='little')[:,:n].T
        assert abs(float(bits.mean())-layer['mean_on'])<1e-6
        if 'image_on_fraction' in layer:
            assert len(layer['image_on_fraction'])==n
            assert np.max(np.abs(bits.mean(1)-np.array(layer['image_on_fraction'])))<1e-6
        if args.cache:
            source=np.load(args.cache/(layer['id']+'.bits.npy'),mmap_mode='r')
            assert np.array_equal(np.packbits(bits,axis=1,bitorder='little'),source)
        channels=load_json(args.data/layer['channels_url'])
        expected_rates=bits.mean(0)
        assert np.max(np.abs(expected_rates-np.array(channels['gate_on_rate'])))<1e-5
        shape=layer['shape']
        expected_fraction=bits.reshape(n,*shape).mean((2,3))
        assert np.max(np.abs(expected_fraction-np.array(channels['on_fraction'])))<=5.1e-5
        positive=np.array(channels['positive_mean']);signed=np.array(channels['signed_mean']);absolute=np.array(channels['abs_mean'])
        assert np.max(np.abs(2*positive-signed-absolute))<2.1e-4
        if layer['kind']=='output':
            assert np.max(np.abs(signed-np.array(channels['branch_mean'])-np.array(channels['skip_mean'])))<3.1e-4
        nearest=np.array(layer['nearest_neighbors'])
        assert nearest.shape==(n,5)
        assert np.all(nearest!=np.arange(n)[:,None])
        measured=(labels[nearest]==labels[:,None]).mean()
        assert abs(measured-layer['knn_purity'])<1e-6
        # Ties are legitimate; every exported neighbor must lie within the fifth
        # nearest exact full-code distance, regardless of topk tie-breaking.
        for row in [0,n//2,n-1]:
            distance=np.count_nonzero(bits!=bits[row],axis=1)
            distance[row]=f+1
            threshold=np.partition(distance,4)[4]
            assert np.max(distance[nearest[row]])<=threshold
        for i,detail in exemplar_details.items():
            record=detail['layers'][layer['id']]
            q=np.array(record['z'],dtype=np.int8)
            assert q.size==f and np.all(np.isfinite(record['scale']))
            nonzero=q!=0
            assert np.array_equal(q[nonzero]>0,bits[i,nonzero]>0)
        print('PASS',layer['id'],'complete signs, summaries, Hamming neighbors, exemplar details',flush=True)
    result={'passed':True,'images':n,'layers':17,'gates_per_image':557056,'spatial_magnitude_images':len(cached_details),'assertions':'bit layout/cache equality, sign rates, all channel on fractions, residual means, positive/abs consistency, exact Hamming neighbor thresholds, quantized detail sign consistency'}
    (args.data/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
