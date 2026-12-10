#!/usr/bin/env python3
# PAPER OBJECT: Table S22, right: the magnitude endpoints (408) whose joint band gives the per-layer counts.
# This script re-aggregates the per-trial outputs of its own run directory, which are not
# part of this package (they hold per-name trial records). Pass that directory as the first
# argument, or set RUN_DIR; the published result it produced is in outputs/layer_grid_magnitude_audit.json.
"""Magnitude estimands of the fixed layer grid (no layer selection).

Extends the selection-free grid to the signed, absolute and per-pair-absolute mean differences
at every layer and magnitude (136 endpoints x 3 estimands = 408) under one max-standardized
simultaneous band. The per-layer counts reported in the appendix come from this band."""
import sys
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib,importlib.util,json,pathlib,time
import numpy as np
R=Path(os.environ.get('RUN_DIR', (sys.argv[1] if len(sys.argv) > 1 else '.')))
D=R/'cpu_selection_free_20261029'/'magnitude_audit_20261029'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):
 t=p.with_name(p.name+'.tmp');assert not p.exists() and not t.exists();t.write_text(json.dumps(v,indent=2)+'\n');t.chmod(0o600);os.replace(t,p)
def main():
 f=read(D/'FROZEN.json');assert f['script_sha256']==sha(pathlib.Path(__file__))
 for p,h in f['inputs'].items():assert sha(pathlib.Path(p))==h
 write(D/'STARTED.json',{'epoch':time.time(),'frozen_sha256':sha(D/'FROZEN.json')})
 s=importlib.util.spec_from_file_location('fixed',R/'cpu_selection_free_20261029'/'selection_free.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
 b=[];c=[];names=[];err=0.
 for fam,ls in a.LAYERS.items():
  z={mode:{q['pair_id']:q for q in read(R/f'{fam}_{mode}'/'results.json')['records']} for mode in ('base','inst')}
  for l in ls:
   v={mode:[] for mode in z}
   for mode in z:
    for i in range(26):
     x,_=a.extract(z[mode][i],l);y=a.scalar(z[mode][i],l)
     err=max(err,max(abs(x[k]-y[k]) for k in x));v[mode].append(x)
   for m in a.METRICS:
    names.append((fam,l,m));b.append([x[m] for x in v['base']]);c.append([x[m] for x in v['inst']])
 b=np.array(b).T;c=np.array(c).T;assert b.shape==c.shape==(26,136)
 bm=b.mean(0);cm=c.mean(0)
 signed=cm-bm;global_abs=abs(cm)-abs(bm);pair_abs=(abs(c)-abs(b)).mean(0)
 # Fixed synthetic examples distinguish estimands and negative-coupling growth.
 assert abs(np.mean([-2.,2.]))==0 and np.mean(abs(np.array([-2.,2.])))==2
 assert abs(-3.)-abs(-1.)==2 and (-3.)-(-1.)==-2
 rng=np.random.Generator(np.random.PCG64(2026102904));freq=rng.multinomial(26,np.full(26,1/26),10000)
 bb=freq@b/26;bc=freq@c/26
 boot=np.concatenate((bc-bb,abs(bc)-abs(bb),freq@(abs(c)-abs(b))/26),axis=1)
 point=np.concatenate((signed,global_abs,pair_abs));sd=boot.std(0,ddof=1)
 z=np.divide(abs(boot-point),sd,out=np.zeros_like(boot),where=sd>0)
 assert np.all((sd>0)|np.all(boot==point,axis=0));q=float(np.quantile(z.max(1),.95,method='higher'))
 low=point-q*sd;high=point+q*sd;ci=np.quantile(boot,[.025,.975],axis=0)
 # Mean-absolute pair contrast admits the same symmetry-dependent signflip diagnostic.
 # Global absolute means has no such scalar pair difference; withhold a signflip p.
 rng=np.random.Generator(np.random.PCG64(2026102905));cnt=np.zeros(272,dtype=np.int64)
 matrix=np.concatenate((c-b,abs(c)-abs(b)),axis=1);obs=matrix.mean(0)
 for i in range(100):
  sg=rng.integers(0,2,size=(1000,26))*2-1;v=sg@matrix/26;cnt+=(abs(v)>=abs(obs)-1e-12).sum(0)
 p=(cnt+1)/100001;hp=a.holm(p.tolist());baseci=np.quantile(bb,[.025,.975],axis=0);instci=np.quantile(bc,[.025,.975],axis=0)
 rows=[]
 for j,(fam,l,m) in enumerate(names):
  estimands={}
  for k,label in enumerate(('signed_mean_diff','abs_overall_mean_diff','mean_pair_abs_diff')):
   ix=k*136+j;estimands[label]={'mean':float(point[ix]),'pair_bootstrap_ci95':[float(ci[0,ix]),float(ci[1,ix])],'joint408_exploratory_band95':[float(low[ix]),float(high[ix])],'mc_signflip_p':None if k==1 else float(p[j if k==0 else 136+j]),'holm272_p':None if k==1 else hp[j if k==0 else 136+j]}
  rows.append({'family':fam,'layer':l,'metric':m,'base_mean':float(bm[j]),'inst_mean':float(cm[j]),'base_ci95':[float(baseci[0,j]),float(baseci[1,j])],'inst_ci95':[float(instci[0,j]),float(instci[1,j])],'base_zero_crossing':bool(baseci[0,j]<=0<=baseci[1,j]),'inst_zero_crossing':bool(instci[0,j]<=0<=instci[1,j]),'estimands':estimands})
 np.savez_compressed(D/'server_only_arrays.npz',base=b,inst=c,bootstrap_frequencies=freq,bootstrap_endpoints=boot)
 out={'status':'PASS','post_review':True,'n_pairs':26,'n_grid_endpoints':136,'n_estimands':408,'all_names_all_layers_all_amplitudes_reported':True,'joint_critical408':q,'rows':rows,'limitations':['Additional magnitude audit frozen after signed fixed-grid results had been read; neither original preregistration nor independent confirmation.','Signed C, absolute overall mean C and mean absolute pair C are distinct estimands, all reported; no abs transformation selected from its result.','Global absolute means is non-smooth at zero; bootstrap intervals/bands exploratory and zero-crossing flags retained; no signflip p assigned.','No small-base-slope ratio or post hoc orientation flip; directions and full grid frozen as measured.','MC signflip uses100000 draws and plus-one p; assumes symmetry/exchangeability, not randomized-training causality.','Paired name uncertainty only, not direction refitting, training pipeline or new independent families.']}
 write(D/'AGGREGATE.json',out);write(D/'VERIFICATION_RECEIPT.json',{'state':'PASS','frozen_sha256':sha(D/'FROZEN.json'),'aggregate_sha256':sha(D/'AGGREGATE.json'),'independent_scalar_maxerr':err,'arrays_sha256':sha(D/'server_only_arrays.npz'),'synthetic_sign_reversal_and_estimand_test':'PASS'})
 print(json.dumps({'state':'PASS','n_pairs':26,'n_estimands':408,'joint_critical408':q,'max_scalar_error':err}))
if __name__=='__main__':main()
