#!/usr/bin/env python3
"""Build a complete, measured ResNet sign atlas from one frozen checkpoint.

Writes compact web assets to --output. All float16 preactivation arrays and raw
sample caches live under --cache, which must be a scratch/bulk-data directory.
No training, checkpoint mutation, dataset download, or fitted semantic labels.
"""
import argparse
import hashlib
import gzip
import json
import math
import os
import pickle
import platform
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import SmallResNet

CLASSES = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
MEAN = [0.4914,0.4822,0.4465]
STD = [0.2470,0.2435,0.2616]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def save_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    payload=(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n').encode()
    if path.suffix=='.gz':
        path.write_bytes(gzip.compress(payload,compresslevel=6,mtime=0))
    else:
        path.write_bytes(payload)


def array_list(a, digits=4):
    return np.round(np.asarray(a),digits).tolist()


def load_test(archive):
    with tarfile.open(archive,'r:gz') as t:
        member = next(m for m in t.getmembers() if m.name.endswith('/test_batch'))
        d = pickle.load(t.extractfile(member),encoding='bytes')
    return d[b'data'].reshape(-1,3,32,32),np.array(d[b'labels'],dtype=np.int64)


def orient(coords, reference):
    """Remove arbitrary eigenvector rotation/reflection, without using labels."""
    coords = np.asarray(coords,dtype=np.float64)
    reference = np.asarray(reference,dtype=np.float64)
    u,_,v = np.linalg.svd(coords.T @ reference,full_matrices=False)
    coords = coords @ (u @ v)
    # Common RMS scale per map; no per-class transformations.
    coords /= max(np.sqrt(np.mean(np.sum(coords**2,axis=1))),1e-12)
    return coords


def eig_coordinates(gram, device):
    g = torch.as_tensor(gram,dtype=torch.float64,device=device)
    g = (g+g.T)/2
    mean = g.mean(0)
    g = g - mean[:,None] - mean[None,:] + mean.mean()
    eig,vec = torch.linalg.eigh(g)
    eig = eig.clamp_min(0)
    coordinates = vec[:,-2:] * eig[-2:].sqrt()[None,:]
    fraction = float(eig[-2:].sum()/eig.sum().clamp_min(1e-12))
    return coordinates.detach().cpu().numpy(), fraction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint',required=True,type=Path)
    ap.add_argument('--data-archive',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--cache',required=True,type=Path)
    ap.add_argument('--width',type=int,default=64)
    ap.add_argument('--bank-per-class',type=int,default=100)
    ap.add_argument('--exemplars-per-class',type=int,default=2)
    ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed',type=int,default=20261026)
    ap.add_argument('--cpu-threads',type=int,default=4)
    args = ap.parse_args()
    started = time.time()
    torch.set_num_threads(args.cpu_threads)
    if args.device.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    args.output.mkdir(parents=True,exist_ok=True)
    args.cache.mkdir(parents=True,exist_ok=True)
    out = args.output
    for folder in ['bits','channels','details']:(out/folder).mkdir(exist_ok=True)
    xall,yall = load_test(args.data_archive)
    rng = np.random.default_rng(args.seed)
    ids = np.concatenate([rng.permutation(np.flatnonzero(yall==c))[:args.bank_per_class] for c in range(10)])
    ids = rng.permutation(ids)
    images = xall[ids]; labels = yall[ids]; n = len(ids)
    np.save(args.cache/'test_indices.npy',ids)
    np.save(args.cache/'images_uint8.npy',images)
    np.save(args.cache/'labels.npy',labels)
    exemplar_indices=[]
    for c in range(10):exemplar_indices.extend(np.flatnonzero(labels==c)[:args.exemplars_per_class].tolist())
    exemplar_indices=sorted(exemplar_indices)
    exemplar_set=set(exemplar_indices)
    exemplar_data={i:{'image_index':i,'dataset_id':int(ids[i]),'layers':{}} for i in exemplar_indices}
    model = SmallResNet(args.width)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if 'state_dict' in checkpoint:checkpoint=checkpoint['state_dict']
    model.load_state_dict(checkpoint,strict=True)
    model.eval().to(args.device)
    mean = torch.tensor(MEAN,device=args.device)[None,:,None,None]
    std = torch.tensor(STD,device=args.device)[None,:,None,None]
    normal=lambda u:(torch.as_tensor(u,dtype=torch.float32,device=args.device)/255-mean)/std
    with torch.inference_mode():
        sample=normal(images[:2])
        native=model(sample)
        traced,sites,_=model.forward_trace(sample)
        max_error=float((native-traced).abs().max())
        assert torch.allclose(native,traced,atol=1e-5,rtol=1e-5),max_error
    site_shapes={key:list(value.shape[1:]) for key,value in sites.items()}
    assert len(site_shapes)==17
    total_gates=sum(math.prod(v) for v in site_shapes.values())
    print(f'bank={n}; sites={len(site_shapes)}; gates/image={total_gates}; forward trace max error={max_error}',flush=True)
    zcache={key:np.lib.format.open_memmap(args.cache/(key+'.z.float16.npy'),mode='w+',dtype=np.float16,shape=(n,*shape)) for key,shape in site_shapes.items()}
    summaries={key:{k:[] for k in ['signed_mean','abs_mean','on_fraction','positive_mean']} for key in site_shapes}
    for key in site_shapes:
        if key.endswith('.out'):
            summaries[key].update(branch_mean=[],skip_mean=[],branch_rms=[],skip_rms=[])
    logits=[]
    with torch.inference_mode():
        for start in range(0,n,args.batch_size):
            stop=min(n,start+args.batch_size)
            prediction,trace,residual=model.forward_trace(normal(images[start:stop]))
            logits.append(prediction.cpu().numpy())
            for key,z in trace.items():
                zcpu=z.cpu().numpy()
                zcache[key][start:stop]=zcpu.astype(np.float16)
                ss=summaries[key]
                ss['signed_mean'].append(z.mean((2,3)).cpu().numpy())
                ss['abs_mean'].append(z.abs().mean((2,3)).cpu().numpy())
                ss['on_fraction'].append((z>0).float().mean((2,3)).cpu().numpy())
                ss['positive_mean'].append(z.clamp_min(0).mean((2,3)).cpu().numpy())
                if key in residual:
                    branch,skip=residual[key]
                    ss['branch_mean'].append(branch.mean((2,3)).cpu().numpy())
                    ss['skip_mean'].append(skip.mean((2,3)).cpu().numpy())
                    ss['branch_rms'].append(branch.square().mean((2,3)).sqrt().cpu().numpy())
                    ss['skip_rms'].append(skip.square().mean((2,3)).sqrt().cpu().numpy())
                # Save int8 detailed geometry only for explicitly covered examples.
                for bank_index in range(start,stop):
                    if bank_index not in exemplar_set:continue
                    values=zcpu[bank_index-start]
                    scale=float(np.max(np.abs(values))/127) or 1.
                    q=np.clip(np.rint(values/scale),-127,127).astype(np.int8)
                    exemplar_data[bank_index]['layers'][key]={'shape':site_shapes[key],'scale':scale,'z':q.flatten().tolist(),'quantization':'symmetric signed int8; z ≈ q × scale'}
            print(f'extracted {stop}/{n}',flush=True)
    logits=np.concatenate(logits)
    probabilities=torch.softmax(torch.tensor(logits),dim=1).numpy()
    predictions=logits.argmax(1)
    for key,z in zcache.items():z.flush()
    # Render all image thumbnails in one lossless sprite sheet.
    columns=40
    sprite=Image.new('RGB',(columns*32,math.ceil(n/columns)*32))
    for i,img in enumerate(images):sprite.paste(Image.fromarray(img.transpose(1,2,0)),((i%columns)*32,(i//columns)*32))
    sprite.save(out/'images.png',optimize=True)
    for i,data in exemplar_data.items():save_json(out/'details'/f'{i}.json.gz',data)
    normalized_images=normal(images).flatten(1)
    input_gram=normalized_images @ normalized_images.T / normalized_images.shape[1]
    raw_input_coords,input_fraction=eig_coordinates(input_gram,args.device)
    input_coords=orient(raw_input_coords,raw_input_coords)
    del normalized_images,input_gram
    layers=[]
    reference=input_coords
    nbytes=(n+7)//8
    # Re-extract exact signs directly from float32 tensors into packed cache.
    packed={key:np.lib.format.open_memmap(args.cache/(key+'.bits.npy'),mode='w+',dtype=np.uint8,shape=(n,(math.prod(shape)+7)//8)) for key,shape in site_shapes.items()}
    with torch.inference_mode():
        for start in range(0,n,args.batch_size):
            stop=min(n,start+args.batch_size)
            _,trace,_=model.forward_trace(normal(images[start:stop]))
            for key,z in trace.items():packed[key][start:stop]=np.packbits((z>0).flatten(1).cpu().numpy(),axis=1,bitorder='little')
    for key,p in packed.items():p.flush()
    for layer_index,(key,shape) in enumerate(site_shapes.items()):
        f=math.prod(shape)
        bits=np.unpackbits(np.asarray(packed[key]),axis=1,count=f,bitorder='little')
        feature_major=np.packbits(bits.T,axis=1,bitorder='little')
        assert feature_major.shape==(f,nbytes)
        bitfile=out/'bits'/f'{key}.bin.gz'
        bitfile.write_bytes(gzip.compress(feature_major.tobytes(),compresslevel=6,mtime=0))
        b=torch.as_tensor(bits,dtype=torch.float32,device=args.device)
        with torch.inference_mode():
            gram=b @ b.T
            sums=b.sum(1)
            distances=(sums[:,None]+sums[None,:]-2*gram).clamp_min(0)/f
            distances.fill_diagonal_(float('inf'))
            nearest=torch.topk(distances,5,dim=1,largest=False).indices.cpu().numpy()
            local_purity=(labels[nearest]==labels[:,None]).mean(1)
            coords,fraction=eig_coordinates(gram/f,args.device)
        coords=orient(coords,reference);reference=coords
        rates=bits.mean(0)
        ss={k:array_list(np.concatenate(v),4) for k,v in summaries[key].items()}
        channel_rate=bits.reshape(n,*shape).mean((0,2,3))
        variance=rates*(1-rates)
        representatives=np.argsort(-variance,kind='stable')[:min(40,f)]
        ss.update(channel_on_rate=array_list(channel_rate,5),gate_on_rate=array_list(rates,5),representative_gates=representatives.tolist())
        channels_url=f'channels/{key}.json.gz'
        save_json(out/channels_url,ss)
        kind='stem' if key=='stem' else ('branch' if key.endswith('.branch') else 'output')
        block=None if key=='stem' else '.'.join(key.split('.')[:2])
        label='Stem' if key=='stem' else key.replace('layer','Stage ').replace('.branch',' · branch ReLU').replace('.out',' · output ReLU')
        layer={
            'id':key,'name':key,'label':label,'kind':kind,'block':block,'shape':shape,
            'gates':f,'bits':{'url':f'bits/{key}.bin.gz','compression':'gzip','layout':'feature-major','bytes_per_gate':nbytes,'bitorder':'little','shape':[f,nbytes]},
            'coords':array_list(coords,6),'knn_purity':round(float(local_purity.mean()),6),
            'knn_per_image':array_list(local_purity,4),'embedding_variance':round(fraction,6),
            'mean_on':round(float(rates.mean()),6),'image_on_fraction':array_list(bits.mean(1),6),'channels_url':channels_url,
            'representative_gates':representatives.tolist(),
            'knn_by_class':[round(float(local_purity[labels==c].mean()),5) for c in range(10)],
            'nearest_neighbors':nearest.tolist(),
        }
        layers.append(layer)
        np.save(args.cache/(key+'.coords.npy'),coords)
        np.save(args.cache/(key+'.knn.npy'),nearest)
        print(f'mapped {key}: {shape}; full-code 5NN purity={local_purity.mean():.3f}; 2D variance={fraction:.3f}',flush=True)
        del bits,feature_major,b,gram,distances
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
    manifest={
        'schema_version':'resnet-sign-atlas/1','title':'ResNet Sign Atlas','classes':CLASSES,
        'model':{'name':'CIFAR ResNet-18','width':args.width,'accuracy':float(np.mean(predictions==labels)),'architecture':'CIFAR SmallResNet / 8 BasicBlocks / ReLU','base_width':args.width,'parameters':sum(p.numel() for p in model.parameters()),'gate_sites':17,'gates_per_image':total_gates,'checkpoint_sha256':sha256(args.checkpoint),'mode':'eval; BatchNorm running statistics frozen','bank_accuracy':float(np.mean(predictions==labels))},
        'provenance':{'seed':args.seed,'dataset':'CIFAR-10 official test set','dataset_archive_sha256':sha256(args.data_archive),'bank_per_class':args.bank_per_class,'selection':'seeded random, class-balanced; no model-dependent selection','torch':torch.__version__,'numpy':np.__version__,'python':platform.python_version(),'device':str(args.device),'gpu':torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith('cuda') else None,'forward_trace_max_abs_error':max_error,'elapsed_seconds':round(time.time()-started,2)},
        'normalization':{'mean':MEAN,'std':STD,'input_scale':255},
        'images':[{'id':int(ids[i]),'index':i,'label':int(labels[i]),'pred':int(predictions[i]),'prediction':int(predictions[i]),'probabilities':array_list(probabilities[i],6),'detail_url':f'details/{i}.json.gz' if i in exemplar_set else None} for i in range(n)],
        'sprite':{'url':'images.png','tile':32,'columns':columns,'rows':math.ceil(n/columns)},
        'input_coords':array_list(input_coords,6),'input_embedding_variance':round(input_fraction,6),
        'layers':layers,
        'trace_coverage':{'complete_sign_images':n,'complete_sign_gates_per_image':total_gates,'pooled_magnitude_images':n,'spatial_magnitude_images':len(exemplar_indices),'spatial_magnitude_indices':exemplar_indices,'spatial_magnitude_format':'signed int8 with per-image, per-layer scale; approximate values, exact signs use bits files','raw_preactivations':'float16 arrays retained in raw scratch cache; exact signs independently exported from float32 inference'},
        'map_method':{'name':'PCA of complete spatial binary gate vector (classical MDS of sqrt Hamming distance)','labels_used':False,'alignment':'orthogonal Procrustes, successive layers, using matching image IDs; isotropic RMS rescaling','metric':'5 nearest neighbors in full spatial Hamming code, leave one bank image out; descriptive class-label purity, not classifier test accuracy','projection_warning':'2D projection discards dimensions; a projected ON/OFF partition is not an exact input-space hyperplane or activation-region boundary','input':'PCA of normalized pixels, same image bank'},
    }
    save_json(out/'manifest.json',manifest)
    save_json(args.cache/'manifest.json',manifest)
    print('DONE',json.dumps({'images':n,'sites':17,'gates':total_gates,'accuracy':manifest['model']['bank_accuracy'],'web_bytes':sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),'seconds':time.time()-started}),flush=True)

if __name__=='__main__':main()
