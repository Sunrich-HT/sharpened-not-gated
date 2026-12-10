#!/usr/bin/env python3
# PAPER OBJECT: Table S26: the two-sided rank-8 band erasure.
# This script re-aggregates the per-trial outputs of its own run directory, which are not
# part of this package (they hold per-name trial records). Pass that directory as the first
# argument, or set RUN_DIR; the published result it produced is in outputs/band_erasure.json.
"""Norm reconstruction and the pre-frozen four-endpoint analysis of the rank-8 band edit."""
import os, sys
import json,math
from pathlib import Path
import numpy as np
import torch
from eraser_new_names import exact,holm,bootstrap

ROOT=Path(os.environ.get('RUN_DIR', (sys.argv[1] if len(sys.argv) > 1 else '.')))
MASK=json.loads((ROOT/'BAND_TOKEN_MASK_v1.json').read_text())['model_masks']

def main():
 results=[];diagnostics={}
 for ix,tag in enumerate(('qwen_inst','gemma_inst')):
  out=ROOT/'band_fresh_queue'/(tag+'_formal');d=json.loads((out/'results.json').read_text())
  assert d['status']=='complete' and not d['preflight'] and d['tag']==tag
  ids=[x['pair_id'] for x in MASK[tag] if x['valid_all_three']];n=len(ids)
  assert n==(9 if tag=='qwen_inst' else 14) and d['n_pairs']==n and d['forward_count']==n*3*46
  paired=[];over=0;zero=0;maxerr=0.;post_outside=0
  for pi in ids:
   sample=[]
   for pr in range(3):
    z=torch.load(out/f'pair{pi:02d}_probe{pr}.pt',map_location='cpu',weights_only=True);r=z['record'];assert (r['pair'],r['probe'])==(pi,pr)
    tr=z['traces'];assert len(tr)==11*4*3
    ref={(t['meta']['mode'],t['meta']['side'],t['layer']):t['actual_norm'] for t in tr if t['meta']['axis']=='rank8'};assert len(ref)==12
    for t in tr:
     before=t['before'].float();after=t['after'].float();direction=t['direction'].float();actual=float(torch.linalg.vector_norm((after-before).double()));assert math.isfinite(actual)
     assert abs(actual-t['actual_norm'])<2e-5
     recon=(before+float(t['alpha'])*direction).half().float();assert torch.equal(recon,after)
     if t['meta']['axis']!='rank8':
      target=ref[(t['meta']['mode'],t['meta']['side'],t['layer'])];assert abs(target-t['target_norm'])<1e-7
      assert abs(actual-target)<=max(1e-6,.005*target)+1e-7
      if target>0:maxerr=max(maxerr,abs(actual-target)/target)
      else:zero+=1
      if t['alpha']>1:over+=1
    learn=r['axes']['rank8'];rnd=[r['axes'][f'random8_{j}'] for j in range(10)];clean=r['TE'];sign=1 if clean>0 else -1 if clean<0 else 0
    sample.append([abs(learn['TE_erased'])-np.mean([abs(z['TE_erased']) for z in rnd]),sign*(learn['TE_restored']-learn['TE_erased'])-np.mean([sign*(z['TE_restored']-z['TE_erased']) for z in rnd])])
   paired.append(np.mean(sample,axis=0))
  arr=np.asarray(paired);assert arr.shape==(n,2)
  for j,key in enumerate(('absolute_residual_vs_random','aligned_restoration_gain_vs_random')):
   x=arr[:,j];results.append({'model':tag,'endpoint':key,'name_pairs':n,'mean':float(x.mean()),'bootstrap_ci95':bootstrap(x,433460+ix*3+j),'conditional_signflip_p':exact(x)})
  diagnostics[tag]={'valid_pairs':n,'excluded_pairs':16-n,'max_random_norm_relative_error':maxerr,'zero_norm_targets':zero,'random_alpha_past_target_count':over,'reconstruction':'PASS'}
 for r,p in zip(results,holm([r['conditional_signflip_p'] for r in results])):r['holm4_p']=p
 ans={'status':'complete','results':results,'diagnostics':diagnostics,'limitations':['conditional on fixed Q, layer and held-out-name tokenizer mask','sign-flip assumes unverified name-cluster symmetry','equal-norm random directions are not random midpoint erasures','no inference about commercial model training or real hiring']}
 with (ROOT/'BAND_FRESH_INDEPENDENT_ANALYSIS_fp64_v2.json').open('x') as f:json.dump(ans,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps({'status':'complete','endpoint_count':len(results),'diagnostics':diagnostics}))

if __name__=='__main__':main()
