#!/usr/bin/env python3
"""Discover and audit readable structure in a frozen ResNet sign atlas.

No new teacher training. Channel families and nonlinear image embeddings use no
class labels. Gate trees and class detectors use a fixed discovery half only;
all reported confirmation outcomes use the untouched other half of the bank.
"""
import argparse
import gzip
import inspect
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits


def read_json(path):
    data=Path(path).read_bytes()
    if str(path).endswith('.gz'):data=gzip.decompress(data)
    return json.loads(data)


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n').encode()
    path.write_bytes(gzip.compress(payload,compresslevel=6,mtime=0) if path.suffix=='.gz' else payload)


def rounded(a,d=5):return np.asarray(a).round(d).tolist()


def entropy(hist):
    hist=np.asarray(hist,dtype=np.float64);total=hist.sum()
    if not total:return 0.
    p=hist[hist>0]/total
    return float(-np.sum(p*np.log2(p)))


def stats(indices,labels,nclasses=10):
    hist=np.bincount(labels[indices],minlength=nclasses)
    n=len(indices)
    return hist,int(n),entropy(hist),float(hist.max()/n) if n else 0.


def entropy_columns(counts):
    total=counts.sum(0)
    term=torch.where(counts>0,counts*(counts.clamp_min(1).log2()-total.clamp_min(1).log2()[None,:]),torch.zeros_like(counts))
    return -term.sum(0)/total.clamp_min(1)


def greedy_tree(bits_tensor,bits_numpy,labels,discovery,confirmation,classes,max_depth=3,min_leaf=12):
    """Search every spatial gate at every node; labels never enter geometry."""
    allowed=np.flatnonzero(np.isin(labels,classes))
    discovery=np.intersect1d(discovery,allowed)
    confirmation=np.intersect1d(confirmation,allowed)
    discovery_mask=np.zeros(len(labels),dtype=bool);discovery_mask[discovery]=True
    confirmation_mask=np.zeros(len(labels),dtype=bool);confirmation_mask[confirmation]=True
    nclasses=10
    nodes=[];leaves=[]
    device=bits_tensor.device
    label_tensor=torch.as_tensor(labels,device=device)

    def visit(members,parent,depth,path_gates):
        di=members[discovery_mask[members]];ci=members[confirmation_mask[members]]
        dh,dn,de,dp=stats(di,labels);ch,cn,ce,cp=stats(ci,labels)
        node_id=len(nodes)
        node={'id':node_id,'parent':parent,'depth':depth,'gate':None,'off':None,'on':None,
              'members':members.tolist(),'discovery_counts':dh.tolist(),'confirmation_counts':ch.tolist(),
              'discovery_n':dn,'confirmation_n':cn,'train_entropy':round(de,6),'validation_entropy':round(ce,6),
              'train_purity':round(dp,6),'validation_purity':round(cp,6),'prediction':int(dh.argmax()),'gain_bits':0.}
        nodes.append(node)
        if depth>=max_depth or dn<2*min_leaf or de<1e-10:
            leaves.append(node_id);return node_id
        index=torch.as_tensor(di,device=device)
        one_hot=torch.nn.functional.one_hot(label_tensor[index],nclasses).to(torch.float32)
        values=bits_tensor[index]
        on=one_hot.T @ values
        parent_counts=torch.as_tensor(dh,dtype=torch.float32,device=device)[:,None]
        off=parent_counts-on
        on_n=on.sum(0);off_n=off.sum(0)
        gain=de-(on_n*entropy_columns(on)+off_n*entropy_columns(off))/dn
        admissible=(on_n>=min_leaf)&(off_n>=min_leaf)
        if path_gates:
            admissible[torch.as_tensor(path_gates,device=device)]=False
        gain=torch.where(admissible,gain,torch.full_like(gain,-float('inf')))
        gate=int(gain.argmax().item());best=float(gain[gate].item())
        if not np.isfinite(best) or best<=1e-8:
            leaves.append(node_id);return node_id
        membership=bits_numpy[members,gate]>0
        assert np.any(membership) and np.any(~membership)
        node['gate']=gate;node['gain_bits']=round(best,6)
        node['off']=visit(members[~membership],node_id,depth+1,path_gates+[gate])
        node['on']=visit(members[membership],node_id,depth+1,path_gates+[gate])
        return node_id

    visit(allowed,None,0,[])
    root_entropy=nodes[0]['validation_entropy']
    validation_correct=0
    weighted_entropy=0.
    for leafid in leaves:
        node=nodes[leafid]
        validation_correct+=node['confirmation_counts'][node['prediction']]
        weighted_entropy+=node['confirmation_n']*node['validation_entropy']
    confirmation_n=len(confirmation)
    tree={'classes':[int(c) for c in classes],'max_depth':max_depth,'min_discovery_leaf':min_leaf,'candidate_gates':int(bits_tensor.shape[1]),
          'nodes':nodes,'leaves':leaves,'metrics':{
              'validation_accuracy':round(validation_correct/max(confirmation_n,1),6),
              'weighted_confirmation_entropy':round(weighted_entropy/max(confirmation_n,1),6),
              'root_entropy':round(root_entropy,6),
              'confirmation_entropy_reduction':round(root_entropy-weighted_entropy/max(confirmation_n,1),6),
              'confirmation_n':confirmation_n,
              'baseline_accuracy':round(max(nodes[0]['confirmation_counts'])/max(confirmation_n,1),6),
              'discovery_n':len(discovery),
          }}
    # Exact membership and disjoint coverage assertions are independent of fitting.
    leaf_members=np.concatenate([nodes[i]['members'] for i in leaves])
    assert np.array_equal(np.sort(leaf_members),allowed)
    assert len(np.unique(leaf_members))==len(allowed)
    return tree


def class_detectors(bits_tensor,bits_numpy,labels,discovery,confirmation,k=10):
    device=bits_tensor.device
    lt=torch.as_tensor(labels,device=device)
    di=torch.as_tensor(discovery,device=device);ci=torch.as_tensor(confirmation,device=device)
    td=bits_tensor[di];tc=bits_tensor[ci]
    yd=torch.nn.functional.one_hot(lt[di],10).to(torch.float32)
    yc=torch.nn.functional.one_hot(lt[ci],10).to(torch.float32)
    dp=yd.T@td;cp=yc.T@tc
    dn=yd.sum(0)[:,None];cn=yc.sum(0)[:,None]
    all_d=td.sum(0)[None,:];all_c=tc.sum(0)[None,:]
    result=[]
    for c in range(10):
        tpr=dp[c]/dn[c].clamp_min(1)
        tnr=1-(all_d[0]-dp[c])/(len(discovery)-dn[c]).clamp_min(1)
        score=(tpr+tnr)/2
        orient=torch.where(score>=.5,torch.ones_like(score),-torch.ones_like(score))
        accuracy=torch.maximum(score,1-score)
        # Prevent near-constant predicates from ranking as meaningful.
        supported=(all_d[0]>=15)&(all_d[0]<=len(discovery)-15)
        candidates=torch.nonzero(supported,as_tuple=False).flatten()
        ranked=candidates[torch.argsort(accuracy[candidates],descending=True,stable=True)[:k]].cpu().numpy()
        gates=[]
        for gate in ranked:
            orientation=int(orient[gate].item())
            confirm_ba=.5*(cp[c,gate]/cn[c].clamp_min(1)+1-(all_c[0,gate]-cp[c,gate])/(len(confirmation)-cn[c]).clamp_min(1))
            if orientation<0:confirm_ba=1-confirm_ba
            on=(bits_numpy[confirmation,gate]>0)
            on_hist=np.bincount(labels[confirmation][on],minlength=10)
            off_hist=np.bincount(labels[confirmation][~on],minlength=10)
            gates.append({'gate':int(gate),'orientation':orientation,'discovery_balanced_accuracy':round(float(accuracy[gate].item()),6),
                          'confirmation_balanced_accuracy':round(float(confirm_ba.item()),6),'on_hist':on_hist.tolist(),'off_hist':off_hist.tolist(),
                          'confirmation_on_n':int(on.sum()),'confirmation_off_n':int((~on).sum())})
        result.append({'class_id':c,'gates':gates})
    return result


def channel_families(on_fraction,bits,shape,labels,discovery,confirmation,count=10):
    response=np.asarray(on_fraction,dtype=np.float64)
    c,h,w=shape
    assert response.shape==(len(labels),c)
    train=response[discovery]
    mean=train.mean(0);std=train.std(0)
    active=np.flatnonzero(std>1e-7)
    constant=np.flatnonzero(std<=1e-7)
    assignments=np.full(c,-1,dtype=np.int32)
    if len(active)>1:
        profiles=((train[:,active]-mean[active])/std[active]).T
        hierarchy=linkage(profiles,method='ward',metric='euclidean',optimal_ordering=True)
        clustered=fcluster(hierarchy,t=min(count,len(active)),criterion='maxclust')
        assignments[active]=clustered
    elif len(active):assignments[active]=1
    groups=[np.flatnonzero(assignments==k) for k in sorted(set(assignments[active].tolist()))]
    groups=sorted(groups,key=lambda a:(-len(a),int(a.min())))
    if len(constant):groups.append(constant)
    gate_rates=bits[discovery].mean(0)
    gate_variance=gate_rates*(1-gate_rates)
    families=[]
    for number,channels in enumerate(groups):
        is_constant=bool(np.all(std[channels]<=1e-7))
        values=response[:,channels].mean(1)
        centered=train[:,channels]-train[:,channels].mean(0)
        norm=np.linalg.norm(centered,axis=0)
        valid=norm>1e-9
        corr=np.zeros((len(channels),len(channels)))
        if valid.any():
            normalized=centered[:,valid]/norm[valid]
            corr[np.ix_(valid,valid)]=normalized.T@normalized
        order=np.argsort(-corr.mean(1),kind='stable')
        representatives=channels[order[:min(3,len(channels))]]
        gates=[]
        gate_correlations=[]
        family_discovery=values[discovery]
        family_centered=family_discovery-family_discovery.mean()
        family_std=family_discovery.std()
        for channel in representatives:
            offset=int(channel)*h*w
            local=gate_variance[offset:offset+h*w]
            spatial_bits=bits[discovery,offset:offset+h*w]
            covariance=family_centered@spatial_bits/len(discovery)
            correlation=np.divide(covariance,np.sqrt(local)*family_std,out=np.zeros_like(covariance),where=(np.sqrt(local)*family_std)>1e-12)
            chosen=int(correlation.argmax()) if np.max(correlation)>1e-10 else int(local.argmax())
            gates.append(offset+chosen)
            gate_correlations.append(round(float(correlation[chosen]),5))
        def coherence(indices):
            if len(channels)<2 or is_constant:return None
            corr=np.corrcoef(response[indices][:,channels].T)
            upper=corr[np.triu_indices(len(channels),1)]
            finite=upper[np.isfinite(upper)]
            return round(float(finite.mean()),5) if len(finite) else None
        family={'id':number,'label':('Constant-response channels' if is_constant else f'Family {number+1:02d}'),'channels':channels.tolist(),
                'representative_channels':representatives.tolist(),'representative_gates':gates,'representative_gate_correlations':gate_correlations,'representative_gate_selection':'Highest positive discovery correlation of the exact spatial gate with this family mean response, within each representative channel; no class labels.',
                'examples':np.argsort(-values,kind='stable')[:12].tolist(),'examples_confirmation':confirmation[np.argsort(-values[confirmation],kind='stable')[:12]].tolist(),'counterexamples':np.argsort(values,kind='stable')[:12].tolist(),
                'class_response':[round(float(values[confirmation[labels[confirmation]==k]].mean()),5) for k in range(10)],
                'response':rounded(values,5),'mean_response':round(float(values.mean()),5),'coherence':{'discovery':coherence(discovery),'confirmation':coherence(confirmation)},
                'constant_response':is_constant}
        families.append(family)
    assert sorted([c for family in families for c in family['channels']])==list(range(shape[0]))
    return families


def nonlinear_map(bits_tensor,reference,seed,iterations,perplexity,threads):
    n,f=bits_tensor.shape
    with torch.inference_mode():
        gram=bits_tensor@bits_tensor.T
        total=bits_tensor.sum(1)
        distance=(total[:,None]+total[None,:]-2*gram).clamp_min(0)/f
        distance=distance.sqrt().cpu().numpy()
        np.fill_diagonal(distance,0.)
    assert np.max(np.abs(distance-distance.T))<1e-6
    kwargs={'n_components':2,'metric':'precomputed','init':'random','learning_rate':'auto','perplexity':min(perplexity,(n-1)/3),'random_state':seed,'method':'barnes_hut','n_jobs':threads}
    params=inspect.signature(TSNE).parameters
    kwargs['max_iter' if 'max_iter' in params else 'n_iter']=iterations
    fitted=TSNE(**kwargs)
    coords=fitted.fit_transform(distance)
    coords=coords.astype(np.float64);coords-=coords.mean(0)
    ref=np.asarray(reference,dtype=np.float64);ref-=ref.mean(0)
    u,_,v=np.linalg.svd(coords.T@ref,full_matrices=False)
    coords=coords@(u@v)
    coords/=max(np.sqrt(np.mean(np.sum(coords**2,axis=1))),1e-12)
    return coords,{'method':'t-SNE of full spatial-code sqrt Hamming distances','perplexity':kwargs['perplexity'],'iterations':iterations,'kl_divergence':round(float(fitted.kl_divergence_),6),'labels_used':False,'global_distances_preserved':False}



def family_links(layers,confirmation,major_indices=(0,4,8,12,16),minimum_correlation=.20):
    """Describe shared response profiles, never anatomical/causal wiring."""
    stages=[layer for layer in layers if layer['index'] in major_indices]
    stages=sorted(stages,key=lambda layer:layer['index'])
    links=[]
    for source,target in zip(stages,stages[1:]):
        for family in target['families']:
            t=np.asarray(family['response'],dtype=np.float64)[confirmation];t=t-t.mean()
            tn=np.linalg.norm(t)
            if tn<1e-9:continue
            candidates=[]
            for other in source['families']:
                s=np.asarray(other['response'],dtype=np.float64)[confirmation];s=s-s.mean()
                sn=np.linalg.norm(s)
                if sn<1e-9:continue
                correlation=float(np.dot(s,t)/(sn*tn))
                if correlation>=minimum_correlation:
                    candidates.append((correlation,other['id']))
            for correlation,source_family in sorted(candidates,reverse=True)[:2]:
                links.append({'source_layer':source['id'],'source_index':source['index'],'source_family':source_family,
                              'target_layer':target['id'],'target_index':target['index'],'target_family':family['id'],
                              'score':round(correlation,6),'metric':'Pearson correlation of confirmation-image family responses','causal':False})
    return {'stages':[{'id':layer['id'],'index':layer['index']} for layer in stages],
            'metric':'Confirmation-image response correlation; shared patterns, not causal wiring',
            'minimum_correlation':minimum_correlation,'maximum_sources_per_target':2,'links':links}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True,type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--cache',type=Path)
    ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--families',type=int,default=10)
    ap.add_argument('--max-depth',type=int,default=3)
    ap.add_argument('--min-leaf',type=int,default=12)
    ap.add_argument('--seed',type=int,default=20261027)
    ap.add_argument('--tsne-iterations',type=int,default=750)
    ap.add_argument('--perplexity',type=float,default=30)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--layers',nargs='*',help='Optional subset for smoke checks')
    ap.add_argument('--skip-tsne',action='store_true')
    args=ap.parse_args()
    started=time.time();threadpool_limits(args.threads);torch.set_num_threads(args.threads)
    if args.device.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32=True
    manifest=read_json(args.data/'manifest.json')
    labels=np.array([im['label'] for im in manifest['images']],dtype=np.int64);n=len(labels)
    rng=np.random.default_rng(args.seed)
    discovery=[];confirmation=[]
    for c in range(10):
        indices=rng.permutation(np.flatnonzero(labels==c));middle=len(indices)//2
        discovery.extend(indices[:middle]);confirmation.extend(indices[middle:])
    discovery=np.sort(np.array(discovery));confirmation=np.sort(np.array(confirmation))
    assert not np.intersect1d(discovery,confirmation).size
    assert len(discovery)+len(confirmation)==n
    output={'schema_version':'resnet-structure-atlas/1','classes':manifest['classes'],'image_count':n,'seed':args.seed,
            'discovery_indices':discovery.tolist(),'confirmation_indices':confirmation.tolist(),'discovery_counts':np.bincount(labels[discovery],minlength=10).tolist(),'confirmation_counts':np.bincount(labels[confirmation],minlength=10).tolist(),
            'method':{
                'families':'Ward hierarchical clustering of standardized discovery-image channel ON-fraction profiles; class labels do not enter clustering. Constant profiles are retained separately.',
                'family_response':'Mean spatial ON fraction across the family channels; class-response bars use confirmation examples and are descriptive, not semantic labels.',
                'tree':'Depth-3 greedy information-gain splits over EVERY raw spatial gate at the site; fitted only on discovery images. OFF/ON membership is exact. Confirmation labels never select gates.',
                'detectors':'Top 10 supported single raw-gate literals per class, ranked by discovery balanced accuracy; confirmation values evaluate the frozen rule.',
                'embedding':'Label-free t-SNE of complete-code sqrt Hamming distances; preserves local neighborhoods approximately, not global distances or exact activation-region geometry.',
                'scope':'The discovery/confirmation split is internal to the already selected official-test atlas bank. These are held-out descriptive atlas associations, not a new generalization claim for teacher training or proof of semantic concepts.',
                'families_count':args.families,'max_tree_depth':args.max_depth,
            },'layers':[]}
    reference=np.array(manifest['input_coords'])
    selected_layers=[l for l in manifest['layers'] if not args.layers or l['id'] in args.layers]
    for index,layer in enumerate(selected_layers):
        print('Loading',layer['id'],flush=True)
        f=math.prod(layer['shape'])
        rawfile=args.cache/(layer['id']+'.bits.npy') if args.cache else None
        if rawfile is not None and rawfile.exists():
            packed=np.load(rawfile,mmap_mode='r')
            bits=np.unpackbits(packed,axis=1,count=f,bitorder='little')
        else:
            payload=(args.data/layer['bits']['url']).read_bytes()
            if layer['bits'].get('compression')=='gzip' or layer['bits']['url'].endswith('.gz'):payload=gzip.decompress(payload)
            packed=np.frombuffer(payload,dtype=np.uint8).reshape(f,(n+7)//8)
            bits=np.unpackbits(packed,axis=1,bitorder='little')[:,:n].T.copy()
        assert bits.shape==(n,f)
        channels=read_json(args.data/layer['channels_url'])
        print('Families',layer['id'],flush=True)
        families=channel_families(channels['on_fraction'],bits,layer['shape'],labels,discovery,confirmation,args.families)
        tensor=torch.as_tensor(bits,dtype=torch.float32,device=args.device)
        print('Trees',layer['id'],flush=True)
        tree=greedy_tree(tensor,bits,labels,discovery,confirmation,list(range(10)),args.max_depth,args.min_leaf)
        contrasts={}
        for name,classes in [('cat_dog',[3,5]),('automobile_truck',[1,9]),('airplane_ship',[0,8])]:
            contrasts[name]=greedy_tree(tensor,bits,labels,discovery,confirmation,classes,args.max_depth,max(5,args.min_leaf//2))
        detectors=class_detectors(tensor,bits,labels,discovery,confirmation)
        if args.skip_tsne:
            coords=np.asarray(layer['coords']);embedding={'method':'existing PCA; t-SNE skipped','labels_used':False}
        else:
            print('t-SNE',layer['id'],flush=True)
            coords,embedding=nonlinear_map(tensor,reference,args.seed+index,args.tsne_iterations,args.perplexity,args.threads)
            reference=coords
        record={'id':layer['id'],'index':next(i for i,v in enumerate(manifest['layers']) if v['id']==layer['id']),
                'coords_structure':rounded(coords,6),'embedding':embedding,'families':families,'tree':tree,'contrasts':contrasts,'class_gates':detectors}
        output['layers'].append(record)
        print('DONE layer',layer['id'],'families',len(families),'heldout_tree_accuracy',tree['metrics']['validation_accuracy'],'entropy_reduction',tree['metrics']['confirmation_entropy_reduction'],flush=True)
        del tensor,bits,channels
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
    output['family_links']=family_links(output['layers'],confirmation)
    output['elapsed_seconds']=round(time.time()-started,2)
    output['device']=args.device
    output['gpu']=torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith('cuda') else None
    destination=args.output or args.data/'structure.json.gz'
    write_json(destination,output)
    print('SAVED',destination,'bytes',destination.stat().st_size,'seconds',output['elapsed_seconds'],flush=True)

if __name__=='__main__':main()
