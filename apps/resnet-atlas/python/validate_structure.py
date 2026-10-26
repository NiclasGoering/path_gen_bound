"""Independently audit structure artifacts against every original spatial bit."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np

def read(path):
 b=path.read_bytes();return json.loads(gzip.decompress(b) if path.suffix=='.gz' else b)
def entropy(h):
 a=np.asarray(h,dtype=float);p=a[a>0]/max(a.sum(),1);return float(-(p*np.log2(p)).sum())
def recall(coords,nearest):
 c=np.asarray(coords,dtype=float);d=((c[:,None,:]-c[None,:,:])**2).sum(2);np.fill_diagonal(d,np.inf);local=np.argpartition(d,4,axis=1)[:,:5]
 return float(np.mean([len(set(a)&set(b))/5 for a,b in zip(local,nearest)]))

p=argparse.ArgumentParser();p.add_argument('--data',required=True,type=Path);p.add_argument('--enrich',action='store_true');a=p.parse_args();m=read(a.data/'manifest.json');s=read(a.data/'structure.json.gz')
y=np.array([x['label'] for x in m['images']]);N=len(y);di=np.array(s['discovery_indices']);ci=np.array(s['confirmation_indices']);assert len(di)==len(ci)==500
assert not set(di)&set(ci);assert sorted([*di,*ci])==list(range(N));assert np.all(np.bincount(y[di],minlength=10)==50);assert np.all(np.bincount(y[ci],minlength=10)==50)
assert len(s['layers'])==len(m['layers'])==17;summary=[]
for st,l in zip(s['layers'],m['layers']):
 assert st['id']==l['id'];C,H,W=l['shape'];F=C*H*W
 payload=gzip.decompress((a.data/l['bits']['url']).read_bytes());packed=np.frombuffer(payload,dtype=np.uint8).reshape(F,(N+7)//8);bits=np.unpackbits(packed,axis=1,bitorder='little')[:,:N].T
 channel=bits.reshape(N,C,H,W).mean((2,3));covered=[]
 for family in st['families']:
  channels=family['channels'];covered.extend(channels);actual=np.round(channel[:,channels],4).mean(1)
  assert np.max(np.abs(actual-family['response']))<5.2e-6
  assert np.max(np.abs([actual[ci[y[ci]==k]].mean() for k in range(10)]-np.array(family['class_response'])))<5.2e-6
  family['class_response_discovery']=[round(float(actual[di[y[di]==k]].mean()),5) for k in range(10)]
  for g in family['representative_gates']:assert g//(H*W) in channels
 assert sorted(covered)==list(range(C))
 for tree in [st['tree'],*st['contrasts'].values()]:
  nodes={n['id']:n for n in tree['nodes']};allowed=np.flatnonzero(np.isin(y,tree['classes']));root=nodes[0];assert root['members']==allowed.tolist();leaf_members=[];correct=0;weighted=0
  for n in tree['nodes']:
   ids=np.array(n['members']);d=ids[np.isin(ids,di)];c=ids[np.isin(ids,ci)];dh=np.bincount(y[d],minlength=10);ch=np.bincount(y[c],minlength=10)
   assert dh.tolist()==n['discovery_counts'];assert ch.tolist()==n['confirmation_counts'];assert n['prediction']==int(dh.argmax());assert len(d)==n['discovery_n'] and len(c)==n['confirmation_n']
   assert abs(entropy(dh)-n['train_entropy'])<1e-6;assert abs(entropy(ch)-n['validation_entropy'])<1e-6
   if n['gate'] is not None:
    g=n['gate'];assert 0<=g<F;off=nodes[n['off']];on=nodes[n['on']];assert off['members']==ids[bits[ids,g]==0].tolist();assert on['members']==ids[bits[ids,g]>0].tolist()
    gain=entropy(dh)-(off['discovery_n']*entropy(off['discovery_counts'])+on['discovery_n']*entropy(on['discovery_counts']))/len(d);assert abs(gain-n['gain_bits'])<3e-6
   else:
    leaf_members.extend(ids.tolist());correct+=ch[n['prediction']];weighted+=len(c)*entropy(ch)
  assert sorted(leaf_members)==allowed.tolist();cn=int(np.isin(allowed,ci).sum());assert abs(correct/max(cn,1)-tree['metrics']['validation_accuracy'])<1e-6
  assert abs(weighted/max(cn,1)-tree['metrics']['weighted_confirmation_entropy'])<1e-6
 for rec in st['class_gates']:
  k=rec['class_id']
  for g in rec['gates']:
   values=bits[:,g['gate']].astype(bool);sign=values if g['orientation']>0 else ~values
   score=lambda ix:.5*(sign[ix[y[ix]==k]].mean()+(~sign[ix[y[ix]!=k]]).mean())
   assert abs(score(di)-g['discovery_balanced_accuracy'])<1e-6;assert abs(score(ci)-g['confirmation_balanced_accuracy'])<1e-6
 assert np.array(st['coords_structure']).shape==(N,2);assert np.isfinite(st['coords_structure']).all()
 st['embedding']['neighbor_recall_5']=round(recall(st['coords_structure'],l['nearest_neighbors']),6)
 st['embedding']['pca_neighbor_recall_5']=round(recall(l['coords'],l['nearest_neighbors']),6)
 st['embedding']['quality_metric']='Mean fraction of original full-code 5NN retained among 2D 5NN; descriptive on all bank images.'
 summary.append({'id':l['id'],'families':len(st['families']),'tree_confirmation_accuracy':st['tree']['metrics']['validation_accuracy'],'cat_dog_confirmation_accuracy':st['contrasts']['cat_dog']['metrics']['validation_accuracy'],'neighborhood_recall_5':st['embedding']['neighbor_recall_5'],'pca_recall_5':st['embedding']['pca_neighbor_recall_5']})
 print('PASS',l['id'],'exact families, disjoint tree cells, held-out metrics, detector rules, map quality',flush=True)
for link in s['family_links']['links']:
 assert not link['causal'];src=next(f for f in s['layers'][link['source_index']]['families'] if f['id']==link['source_family']);dst=next(f for f in s['layers'][link['target_index']]['families'] if f['id']==link['target_family']);r=np.corrcoef(np.array(src['response'])[ci],np.array(dst['response'])[ci])[0,1]
 assert abs(r-link['score'])<2e-6 and r>=.19999
s['checkpoint_sha256']=m['model']['checkpoint_sha256'];s['bank_image_ids']=[i['id'] for i in m['images']];s['method']['embedding_scope']='Transductive unlabeled visualization of all1,000 bank images; confirmation labels are held out from split and family selection, not image embedding.'
result={'passed':True,'images':N,'discovery':len(di),'confirmation':len(ci),'layers':17,'assertions':'independent raw-bit family responses, exhaustive channel coverage, exact ON/OFF tree memberships and leaf coverage, discovery gains/predictions, confirmation metrics, detector balanced accuracies, family-link correlations, projection neighborhood recall','summary':summary}
(a.data/'structure_validation.json').write_text(json.dumps(result,indent=2)+'\n')
if a.enrich:(a.data/'structure.json.gz').write_bytes(gzip.compress((json.dumps(s,separators=(',',':'),allow_nan=False)+'\n').encode(),compresslevel=6,mtime=0))
print('ALL STRUCTURE AUDITS PASSED',flush=True)
