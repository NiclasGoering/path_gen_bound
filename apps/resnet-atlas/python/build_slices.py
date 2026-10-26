#!/usr/bin/env python3
"""Real ResNet input slices: exact local cells and sampled nonlinear gate maps.

The coordinate plane is x(u,v)=x0+u*d1+v*d2 in normalized model-input space.
Images on this mathematical plane are not clipped, because clipping would make
it non-affine. Exactness refers to the frozen activation-region intersection,
within floating-point tolerance; grid contours are explicitly sampled only.
"""
from __future__ import annotations
import argparse
import hashlib
import gzip
import json
import os
import pickle
import tarfile
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np
import torch
from torch import nn
from PIL import Image
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1=nn.Conv2d(in_c,out_c,3,stride,1,bias=False)
        self.bn1=nn.BatchNorm2d(out_c)
        self.conv2=nn.Conv2d(out_c,out_c,3,1,1,bias=False)
        self.bn2=nn.BatchNorm2d(out_c)
        self.skip=nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.skip=nn.Sequential(nn.Conv2d(in_c,out_c,1,stride,bias=False),nn.BatchNorm2d(out_c))
    def forward(self,x):
        h=F.relu(self.bn1(self.conv1(x)))
        pre=self.bn2(self.conv2(h))+self.skip(x)
        return F.relu(pre),pre


class SmallResNet(nn.Module):
    def __init__(self,k=64):
        super().__init__()
        self.conv1=nn.Conv2d(3,k,3,1,1,bias=False)
        self.bn1=nn.BatchNorm2d(k)
        self.layer1=nn.ModuleList([BasicBlock(k,k),BasicBlock(k,k)])
        self.layer2=nn.ModuleList([BasicBlock(k,2*k,2),BasicBlock(2*k,2*k)])
        self.layer3=nn.ModuleList([BasicBlock(2*k,4*k,2),BasicBlock(4*k,4*k)])
        self.layer4=nn.ModuleList([BasicBlock(4*k,8*k,2),BasicBlock(8*k,8*k)])
        self.fc=nn.Linear(8*k,10)
    def forward(self,x):
        x=F.relu(self.bn1(self.conv1(x)))
        for layer in [self.layer1,self.layer2,self.layer3,self.layer4]:
            for block in layer:x,_=block(x)
        return self.fc(F.adaptive_avg_pool2d(x,1).flatten(1))


def ordinary_trace(model, x):
    z=model.bn1(model.conv1(x)); out=[z]; h=F.relu(z)
    for layer in [model.layer1,model.layer2,model.layer3,model.layer4]:
        for block in layer:
            branch=block.bn1(block.conv1(h)); out.append(branch)
            residual=block.bn2(block.conv2(F.relu(branch)))+block.skip(h)
            out.append(residual);h=F.relu(residual)
    logits=model.fc(F.adaptive_avg_pool2d(h,1).flatten(1))
    return logits,out


def affine_conv(module, triples):
    h=F.conv2d(triples,module.weight,None,module.stride,module.padding,module.dilation,module.groups)
    if module.bias is not None:h[0]+=module.bias[:,None,None]
    return h


def affine_bn(module, triples):
    assert not module.training
    scale=module.weight/torch.sqrt(module.running_var+module.eps)
    h=triples*scale[None,:,None,None]
    h[0]+= (module.bias-module.running_mean*scale)[:,None,None]
    return h


def affine_sequence(modules,triples):
    h=triples
    for module in modules:
        if isinstance(module,nn.Conv2d):h=affine_conv(module,h)
        elif isinstance(module,nn.BatchNorm2d):h=affine_bn(module,h)
        else:raise TypeError(type(module))
    return h


def frozen_trace(model, x0, d1, d2):
    """Each tensor's leading rows are base, d/du, d/dv, respectively."""
    h=torch.cat([x0,d1,d2],0)
    z=affine_bn(model.bn1,affine_conv(model.conv1,h));sites=[z]
    h=z*(z[0]>0)[None]
    for layer in [model.layer1,model.layer2,model.layer3,model.layer4]:
        for block in layer:
            identity=affine_sequence(block.skip,h)
            z=affine_bn(block.bn1,affine_conv(block.conv1,h));sites.append(z)
            a=z*(z[0]>0)[None]
            z=affine_bn(block.bn2,affine_conv(block.conv2,a))+identity;sites.append(z)
            h=z*(z[0]>0)[None]
    pooled=F.adaptive_avg_pool2d(h,1).flatten(1)
    logits=F.linear(pooled,model.fc.weight,None)
    logits[0]+=model.fc.bias
    return logits,sites


def clip_polygon(poly, normal, offset):
    """Keep n·p+c>=0; polygon is CCW. Include boundaries, retaining origin."""
    out=[]
    for i,p in enumerate(poly):
        q=poly[(i+1)%len(poly)]
        a=float(normal@p+offset);b=float(normal@q+offset)
        if a>=0:out.append(p)
        if (a>=0)!=(b>=0):out.append(p+a/(a-b)*(q-p))
    if not out:return np.empty((0,2))
    result=[]
    for p in out:
        if not result or np.linalg.norm(p-result[-1])>1e-14:result.append(p)
    if len(result)>1 and np.linalg.norm(result[0]-result[-1])<1e-14:result.pop()
    return np.asarray(result,dtype='float64')


def intersect_add(poly, normals, offsets, tolerance=1e-10):
    """Constraint generation: add only planes that cut the current polygon."""
    if len(poly)<3:return poly
    for iteration in range(10000):
        values=normals@poly.T+offsets[:,None]
        index=int(np.argmin(values));gate=index//len(poly)
        minimum=float(values.ravel()[index])
        if minimum>=-tolerance:return poly
        poly=clip_polygon(poly,normals[gate],offsets[gate])
        if len(poly)<3:return poly
    raise RuntimeError('Half-space constraint generation failed to converge')


def gate_name(flat,shape,site_id):
    c,h,w=shape
    return {'layer':site_id,'index':int(flat),'channel':int(flat//(h*w)),
            'row':int(flat//w%h),'col':int(flat%w)}


def polygon_edges(poly, all_normals, all_offsets, site_offsets, shapes, site_ids):
    edges=[]
    for i,p in enumerate(poly):
        q=poly[(i+1)%len(poly)];m=(p+q)/2
        # Normalize to distances; constant/zero constraints are not boundaries.
        norm=np.linalg.norm(all_normals,axis=1)
        distance=np.abs(all_normals@m+all_offsets)/np.maximum(norm,1e-30)
        distance[norm<1e-14]=np.inf
        g=int(np.argmin(distance)); is_box=bool(np.any((np.abs(p)>1-1e-10)&(np.abs(q)>1-1e-10)&(np.sign(p)==np.sign(q))))
        record={'from':p.tolist(),'to':q.tolist(),'kind':'window' if is_box else 'gate'}
        if not is_box:
            site=int(np.searchsorted(site_offsets[1:],g,side='right'))
            record.update(gate_name(g-site_offsets[site],shapes[site],site_ids[site]))
            record['distance_residual']=float(distance[g])
        edges.append(record)
    return edges


def read_test(path):
    with tarfile.open(path,'r:gz') as tar:
        member=next(m for m in tar.getmembers() if m.name.endswith('/test_batch'))
        item=pickle.load(tar.extractfile(member),encoding='bytes')
    return item[b'data'].reshape(-1,3,32,32),np.array(item[b'labels'])


def default_ids():
    return ['stem']+[f'layer{s}.{b}.{kind}' for s in range(1,5) for b in range(2) for kind in ['branch','out']]


def image_test_index(image):
    for key in ['test_index','dataset_index','original_index','source_index']:
        if key in image:return int(image[key])
    return int(image['id'])


def directions(shape,device,amplitude=.12):
    """Two orthogonal low-frequency directions, RMS=amplitude in raw pixels."""
    yy,xx=np.meshgrid(np.linspace(-1,1,shape[-2]),np.linspace(-1,1,shape[-1]),indexing='ij')
    a=np.broadcast_to(xx,(3,*xx.shape)).copy();b=np.broadcast_to(yy,(3,*yy.shape)).copy()
    a-=a.mean();b-=b.mean();a/=np.sqrt(np.mean(a*a));b-=np.sum(a*b)/np.sum(a*a)*a;b/=np.sqrt(np.mean(b*b))
    std=np.array([.2470,.2435,.2616])[:,None,None]
    a=(a*amplitude/std).astype('float32');b=(b*amplitude/std).astype('float32')
    return torch.from_numpy(a)[None].to(device),torch.from_numpy(b)[None].to(device)


def candidates(coeff, count):
    z,du,dv=coeff
    sensitivity=np.hypot(du,dv)
    # Finite plausible crossings near the origin; ignore constant units.
    score=np.abs(z)/np.maximum(sensitivity,1e-30)
    score[sensitivity<1e-9]=np.inf
    ids=np.argsort(score,kind='stable')
    selected=[]
    # Span both near and moderate boundaries without requiring semantic labels.
    for rank in np.linspace(0,min(len(ids)-1,2000),count,dtype=int):
        g=int(ids[rank])
        if np.isfinite(score[g]) and g not in selected:selected.append(g)
    return selected


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',required=True);ap.add_argument('--data-archive',required=True)
    ap.add_argument('--manifest');ap.add_argument('--output',required=True)
    ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--bases',type=int,default=4);ap.add_argument('--grid',type=int,default=41)
    ap.add_argument('--batch-size',type=int,default=64);ap.add_argument('--candidates',type=int,default=8)
    ap.add_argument('--amplitude',type=float,default=.12);ap.add_argument('--save-coefficients',action='store_true',default=True)
    ap.add_argument('--no-coefficients',action='store_false',dest='save_coefficients')
    args=ap.parse_args();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if 'state_dict' in ckpt:ckpt=ckpt['state_dict']
    width=ckpt['conv1.weight'].shape[0]
    model=SmallResNet(width);model.load_state_dict(ckpt);model.eval().to(args.device)
    raw,labels=read_test(args.data_archive)
    manifest=json.loads(Path(args.manifest).read_text()) if args.manifest else None
    ids=[x['id'] for x in manifest['layers']] if manifest else default_ids()
    if manifest:
        pool=manifest['images'];chosen=[]
        for label in range(10):
            match=next((x for x in pool if int(x['label'])==label),None)
            if match:chosen.append(match)
        chosen=chosen[:args.bases]
    else:chosen=[{'id':int(np.flatnonzero(labels==label)[0]),'test_index':int(np.flatnonzero(labels==label)[0]),'label':label} for label in range(min(10,args.bases))]
    mean=torch.tensor([.4914,.4822,.4465],device=args.device)[None,:,None,None]
    std=torch.tensor([.2470,.2435,.2616],device=args.device)[None,:,None,None]
    d1,d2=directions(raw.shape,args.device,args.amplitude)
    result={'schema_version':1,'kind':'real_affine_input_slice','checkpoint_sha256':hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            'coordinate_formula':'x(u,v)=normalize(image)+u*d1+v*d2; no pixel clipping',
            'directions':{'kind':'orthogonal horizontal/vertical brightness ramps','raw_pixel_rms':args.amplitude,'range':[-1,1]},
            'exactness':'Local frozen-code cell is a half-space intersection in this input plane, computed to floating-point tolerance. Grid signs are sampled actual nonlinear forward passes, not interpolated exact boundaries.',
            'bases':[]}
    result['directions']['raw_d1']=(d1[0]*std[0]).cpu().numpy()[0].round(7).flatten().tolist()
    result['directions']['raw_d2']=(d2[0]*std[0]).cpu().numpy()[0].round(7).flatten().tolist()
    result['directions']['shape']=[32,32]
    axis=np.linspace(-1,1,args.grid,dtype='float32')
    uv=np.stack(np.meshgrid(axis,axis,indexing='xy'),-1).reshape(-1,2)
    with torch.inference_mode():
        for number,image in enumerate(chosen):
            test_index=image_test_index(image);print('Slice base',number,'test',test_index,flush=True)
            x0=(torch.tensor(raw[test_index:test_index+1],device=args.device,dtype=torch.float32)/255-mean)/std
            ordinary_logits,ordinary=ordinary_trace(model,x0)
            logits,triples=frozen_trace(model,x0,d1,d2)
            base_error=max(float((a[0]-b[0]).abs().max()) for a,b in zip(triples,ordinary))
            if base_error>2e-4:raise RuntimeError(f'Frozen base does not match original {base_error}')
            assert torch.allclose(logits[0],ordinary_logits[0],atol=2e-4,rtol=2e-5)
            shapes=[list(t.shape[1:]) for t in triples]
            coeffs=[t.flatten(1).cpu().numpy().astype('float64') for t in triples]
            site_offsets=np.r_[0,np.cumsum([x.shape[1] for x in coeffs])]
            normals=[];offsets=[]
            for c in coeffs:
                sign=np.where(c[0]>0,1.,-1.)
                normals.append(c[1:].T*sign[:,None]);offsets.append(c[0]*sign)
            A=np.concatenate(normals);c=np.concatenate(offsets)
            base={'image_id':image['id'],'test_index':test_index,'label':int(labels[test_index]),'prediction':int(ordinary_logits.argmax(1)),
                  'base_validation_max_error':base_error,
                  'logit_affine':{'base':logits[0].cpu().tolist(),'du':logits[1].cpu().tolist(),'dv':logits[2].cpu().tolist(),'validity':'inside the full-network frozen-code cell only'},'grid':{'size':args.grid,'range':[-1,1],'row_order':'v ascending, then u ascending','predictions':[]},'layers':[]}
            base_file=f'slice_{number:02d}_base.png'
            Image.fromarray(raw[test_index].transpose(1,2,0)).save(out/base_file)
            base['image_url']=base_file
            tiles=Image.new('RGB',(96,96))
            for iy,v in enumerate([.6,0.,-.6]):
                for ix,u in enumerate([-.6,0.,.6]):
                    preview=((x0+u*d1+v*d2)*std+mean)[0].clamp(0,1).mul(255).round().byte().cpu().numpy().transpose(1,2,0)
                    tiles.paste(Image.fromarray(preview),(ix*32,iy*32))
            sprite_file=f'slice_{number:02d}_plane.png';tiles.save(out/sprite_file)
            base['plane_sprite']={'url':sprite_file,'tile':32,'columns':3,'u':[-.6,0,.6],'v':[.6,0,-.6],'display_clipped':True}
            poly=np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
            selected=[]
            for layer_index,(name,shape,coeff,a,b) in enumerate(zip(ids,shapes,coeffs,normals,offsets)):
                poly=intersect_add(poly,a,b)
                end=site_offsets[layer_index+1]
                assert np.min(A[:end]@poly.T+c[:end,None])>=-2e-8
                edges=polygon_edges(poly,A[:end],c[:end],site_offsets[:layer_index+2],shapes[:layer_index+1],ids[:layer_index+1])
                gates=candidates(coeff,args.candidates)
                for edge in edges:
                    if edge.get('layer')==name and edge['index'] not in gates:gates.append(edge['index'])
                selected.append(gates)
                layer={'id':name,'shape':shape,'cell':{'polygon':poly.tolist(),'edges':edges,'radius':float(np.linalg.norm(poly,axis=1).max()),'area':float(abs(np.dot(poly[:,0],np.roll(poly[:,1],1))-np.dot(poly[:,1],np.roll(poly[:,0],1)))/2)},
                       'gates':[{**gate_name(g,shape,name),'base_preactivation':float(coeff[0,g]),'gradient':[float(coeff[1,g]),float(coeff[2,g])],'on_grid':[]} for g in gates]}
                if args.save_coefficients:
                    file=f'slice_{number:02d}_{layer_index:02d}_coefficients.f32.gz'
                    with gzip.open(out/file,'wb',compresslevel=6) as f:f.write(coeff.T.astype('<f4').tobytes())
                    layer['coefficients']={'url':file,'encoding':'gzip','dtype':'float32','layout':'feature-major [z0,du,dv]','shape':[coeff.shape[1],3],'validity':'affine continuation for the frozen base-image upstream code; globally valid only inside the corresponding upstream cell'}
                base['layers'].append(layer)
            # Validate full-network local affinity at interior points.
            sample=torch.tensor((poly.mean(0)*.6)[None],device=args.device,dtype=x0.dtype)
            local_x=x0+sample[:,0,None,None,None]*d1+sample[:,1,None,None,None]*d2
            local_logits,_=ordinary_trace(model,local_x)
            expected=logits[0]+sample[0,0]*logits[1]+sample[0,1]*logits[2]
            err=float((local_logits[0]-expected).abs().max())
            if err>3e-3:raise RuntimeError(f'Local affine check failed {err}')
            base['local_logit_affinity_max_error']=err
            for start in range(0,len(uv),args.batch_size):
                pair=torch.from_numpy(uv[start:start+args.batch_size]).to(args.device)
                batch=x0+pair[:,0,None,None,None]*d1+pair[:,1,None,None,None]*d2
                pred,states=ordinary_trace(model,batch)
                base['grid']['predictions'].extend(pred.argmax(1).cpu().tolist())
                for li,state in enumerate(states):
                    on=(state.flatten(1)[:,selected[li]]>0).cpu().numpy()
                    for j,gate in enumerate(base['layers'][li]['gates']):gate['on_grid'].extend(on[:,j].astype('uint8').tolist())
            result['bases'].append(base)
            (out/'slices.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print('Saved',out/'slices.json',flush=True)


if __name__=='__main__':main()
