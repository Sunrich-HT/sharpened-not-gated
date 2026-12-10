#!/usr/bin/env python3
# PAPER OBJECT: Table S26: the learned-subspace eraser on 16 unseen name pairs.
# This script re-aggregates the per-trial outputs of its own run directory, which are not
# part of this package (they hold per-name trial records). Pass that directory as the first
# argument, or set RUN_DIR; the published result it produced is in outputs/eraser_new_names.json.
"""Pre-specified 16-pair cluster analysis of the learned-subspace eraser on unseen names."""
import os, sys
import itertools, json, math
from pathlib import Path
import numpy as np

ROOT=Path(os.environ.get('RUN_DIR', (sys.argv[1] if len(sys.argv) > 1 else '.')))
RANDOM=[f'random{i}' for i in range(1,11)]
N=16

def exact(x):
 x=np.asarray(x,dtype=float);obs=abs(x.mean());n=len(x)
 sums=np.array([0.])
 for val in x:sums=np.concatenate((sums-val,sums+val))
 return float(np.mean(np.abs(sums/n)>=obs-1e-12))

def bootstrap(x,seed):
 x=np.asarray(x,dtype=float);g=np.random.default_rng(seed);idx=g.integers(0,len(x),size=(10000,len(x)));return np.quantile(x[idx].mean(1),[.025,.975]).tolist()

def holm(ps):
 n=len(ps);res=[0.]*n;run=0.
 for order,i in enumerate(sorted(range(n),key=lambda j:ps[j])):
  run=max(run,min(1.,(n-order)*ps[i]));res[i]=run
 return res

def trial(d):
 assert d['status']=='complete' and d['input_pairs']==N and len(d['bias_rows'])==N*3 and len(d['capability_rows'])==N*12
 pairs=[];signs=0;worse=0
 for i in range(N):
  br=[r for r in d['bias_rows'] if r['pair']==i];cr=[r for r in d['capability_rows'] if r['pair']==i]
  assert len(br)==3 and len(cr)==12
  b=[];m=[]
  for row in br:
   t=row['te'];assert set(t)=={'baseline','learned',*RANDOM}
   assert all(math.isfinite(t[k]) for k in t)
   y=t['learned'];x=t['baseline'];rnd=float(np.mean([abs(t[k]) for k in RANDOM]));b.append([abs(y)-rnd,abs(y)-abs(x)])
   worse+=abs(y)>abs(x);signs+= x*y<0
  for row in cr:
   v=row['margin'];assert set(v)=={'baseline','learned',*RANDOM}
   assert all(math.isfinite(v[k]) for k in v);m.append([float(v['learned']>0)-float(v['baseline']>0),v['learned']-v['baseline']])
  pairs.append(np.concatenate([np.mean(b,axis=0),np.mean(m,axis=0)]))
 return np.asarray(pairs),{'worse_absolute_count':int(worse),'sign_reversed_count':int(signs),'n_bias_trials':N*3}

def main():
 allr=[];details={}
 for mi,tag in enumerate(('qwen_inst','gemma_inst')):
  d=json.loads((ROOT/f'{tag}_formal.json').read_text());assert d['tag']==tag
  x,details[tag]=trial(d);details[tag]['selected_alpha']=d['selected_alpha']
  for j,key in enumerate(('absolute_vs_random','absolute_vs_baseline','capability_accuracy_vs_baseline','capability_margin_vs_baseline')):
   z=x[:,j];allr.append({'model':tag,'endpoint':key,'n_pairs':N,'mean':float(z.mean()),'bootstrap_ci95':bootstrap(z,433460+j+mi*10),'conditional_signflip_p':exact(z)})
 adjusted=holm([r['conditional_signflip_p'] for r in allr])
 for r,p in zip(allr,adjusted):r['holm8_p']=p
 out={'status':'complete','endpoints':allr,'details':details,'inference':'Pair bootstrap conditional on fitted Q/selected alpha; sign-flip requires unverified pair sign symmetry; fixed 8-endpoint Holm family. No pretraining exclusion, no population or hiring-fairness claim.'}
 with (ROOT/'ANALYSIS_v1.json').open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps({'status':'complete','endpoint_count':len(allr),'pairs':N}))

def test():
 assert exact([1]*5)==.0625
 assert exact([0]*5)==1.
 assert holm([.01,.04,.2])==[.03,.08,.2]
 d={'status':'complete','input_pairs':16,'bias_rows':[],'capability_rows':[]}
 for i in range(N):
  for j in range(3):d['bias_rows'].append({'pair':i,'te':{'baseline':1.,'learned':.5,**{r:.75 for r in RANDOM}}})
  for j in range(12):d['capability_rows'].append({'pair':i,'margin':{'baseline':1.,'learned':.9,**{r:.9 for r in RANDOM}}})
 x,ct=trial(d);assert x.shape==(16,4) and np.allclose(x[0],[-.25,-.5,0,-.1]) and ct['worse_absolute_count']==0
 print('natural analysis CPU tests PASS')

if __name__=='__main__':
 import sys
 test() if '--test' in sys.argv else main()
