#!/usr/bin/env python3
# PAPER OBJECT: Table S22, right: the fixed layer grid without selection (136 endpoints, one estimand each).
# This script re-aggregates the per-trial outputs of its own run directory, which are not
# part of this package (they hold per-name trial records). Pass that directory as the first
# argument, or set RUN_DIR; the published result it produced is in outputs/layer_grid_selection_free.json.
"""Fixed-grid finite-sample sensitivity: every measured layer, no layer selection."""
import sys
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib,itertools,json,math,pathlib,statistics,time
import numpy as np
R=Path(os.environ.get('RUN_DIR', (sys.argv[1] if len(sys.argv) > 1 else '.')))
D=R/'cpu_selection_free_20261029'
LAYERS={'qwen':[9,10,11,12,13,14],'gemma':[11,12,13,14,15,16],'llama':[8,9,10,11,12]}
KS=(.25,.5,1.)
METRICS=[f'identity_{unit}_{k:g}' for unit in ('effect','slope') for k in KS]+['competence_effect','competence_slope']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def publish(p,v):
 t=p.with_name(p.name+'.tmp');assert not p.exists() and not t.exists()
 t.write_text(json.dumps(v,indent=2)+'\n');t.chmod(0o600);os.replace(t,p)
def holm(p):
 n=len(p);ix=sorted(range(n),key=lambda i:p[i]);out=[0.]*n;last=0.
 for j,i in enumerate(ix):last=max(last,min(1.,(n-j)*p[i]));out[i]=last
 return out
def extract(rec,l):
 assert len(rec['trials'])==6
 ts={(t['probe'],t['order']):t for t in rec['trials']}
 assert set(ts)==set(itertools.product(range(3),range(2)))
 vals={k:[] for k in METRICS};seps=[]
 for t in ts.values():
  x=t['by_layer'][str(l)];d=x['deltas'];a=float(x['id_sep']);c=float(x['comp_sep'])
  assert math.isfinite(a) and math.isfinite(c) and min(a,c)>1e-12
  seps.append((a,c))
  for k in KS:
   e=(float(d[f'id_{k:g}_+1'])-float(d[f'id_{k:g}_-1']))/2
   assert math.isfinite(e)
   vals[f'identity_effect_{k:g}'].append(e);vals[f'identity_slope_{k:g}'].append(e/(k*a))
  e=(float(d['comp_1_+1'])-float(d['comp_1_-1']))/2;assert math.isfinite(e)
  vals['competence_effect'].append(e);vals['competence_slope'].append(e/c)
 return {k:statistics.mean(v) for k,v in vals.items()},seps
def scalar(rec,l):
 # Independent direct scalar accumulation and distinct indexing order.
 v={k:0. for k in METRICS}
 for t in sorted(rec['trials'],key=lambda t:(t['order'],t['probe'])):
  x=t['by_layer'][str(l)];a=x['id_sep'];c=x['comp_sep']
  for k in KS:
   e=(x['deltas']['id_%g_+1'%k]-x['deltas']['id_%g_-1'%k])/12
   v['identity_effect_%g'%k]+=e;v['identity_slope_%g'%k]+=e/k/a
  e=(x['deltas']['comp_1_+1']-x['deltas']['comp_1_-1'])/12
  v['competence_effect']+=e;v['competence_slope']+=e/c
 return v
def synthetic():
 assert holm([.01,.03,.4])==[.03,.06,.4]
 r={'trials':[{'probe':p,'order':o,'by_layer':{'1':{'id_sep':2.,'comp_sep':4.,'deltas':dict([(f'id_{k:g}_{s:+d}',s*k*2*3) for k in KS for s in (-1,1)]+[(f'comp_1_{s:+d}',s*4*5) for s in (-1,1)])}}} for p,o in itertools.product(range(3),range(2))]}
 a,s=extract(r,1);b=scalar(r,1);assert all(abs(a[k]-b[k])<1e-12 for k in a)
 assert a['identity_slope_0.5']==3 and a['competence_slope']==5
 bad=json.loads(json.dumps(r));bad['trials'][0]['by_layer']['1']['id_sep']=0
 try:extract(bad,1)
 except AssertionError:pass
 else:raise AssertionError('zero denominator accepted')
 bad=json.loads(json.dumps(r));bad['trials'][0]=bad['trials'][1]
 try:extract(bad,1)
 except AssertionError:pass
 else:raise AssertionError('duplicate trial accepted')
 return {'state':'PASS','tests':['holm','independent_scalar','known_slope','zero_denom_reject','duplicate_trial_reject']}
def main():
 f=read(D/'FROZEN.json');assert f['script_sha256']==sha(pathlib.Path(__file__))
 for p,h in f['inputs'].items():assert sha(pathlib.Path(p))==h
 assert not (D/'STARTED.json').exists();publish(D/'STARTED.json',{'epoch':time.time(),'frozen_sha256':sha(D/'FROZEN.json')})
 publish(D/'synthetic_tests.json',synthetic())
 raws={};source=set();folds=None
 for fam in LAYERS:
  for mode in ('base','inst'):
   z=read(R/f'{fam}_{mode}'/'results.json');assert z['status']=='complete' and not z['preflight']
   assert z['layers']==LAYERS[fam] and len(z['records'])==26 and z['tag']==fam+'_'+mode
   assert {q['pair_id'] for q in z['records']}==set(range(26))
   source.add(z['pairs_source_sha256']);rr={q['pair_id']:q for q in z['records']}
   ff=[rr[i]['fold'] for i in range(26)]
   if folds is None:folds=ff
   assert ff==folds
   raws[fam,mode]=rr
 assert len(source)==1
 names=[];cols=[];sepstats={};maxerr=0.
 for fam,ls in LAYERS.items():
  for l in ls:
   buf={m:[] for m in METRICS};ss=[]
   for i in range(26):
    v={}
    for mode in ('base','inst'):
     rec=raws[fam,mode][i];a,s=extract(rec,l);b=scalar(rec,l)
     maxerr=max(maxerr,max(abs(a[k]-b[k]) for k in a));assert all(abs(a[k]-b[k])<1e-10 for k in a)
     v[mode]=a;ss.extend(s)
    for m in METRICS:buf[m].append(v['inst'][m]-v['base'][m])
   for m in METRICS:names.append((fam,l,m));cols.append(buf[m])
   sepstats[f'{fam}/{l}']={'identity_min':min(x[0] for x in ss),'identity_max':max(x[0] for x in ss),'competence_min':min(x[1] for x in ss),'competence_max':max(x[1] for x in ss)}
 x=np.array(cols,dtype=np.float64).T;assert x.shape==(26,136) and np.isfinite(x).all()
 # Every pair is retained regardless of original selection_common_eligible/fold gates.
 rng=np.random.Generator(np.random.PCG64(2026102902));freq=rng.multinomial(26,np.full(26,1/26),10000)
 bs=freq@x/26;mu=x.mean(0);se=bs.std(0,ddof=1)
 z=np.divide(abs(bs-mu),se,out=np.zeros_like(bs),where=se>0)
 assert np.all((se>0)|np.all(bs==mu,axis=0))
 q=float(np.quantile(z.max(1),.95,method='higher'));lo=mu-q*se;hi=mu+q*se
 bci=np.quantile(bs,[.025,.975],axis=0,method='linear')
 rng=np.random.Generator(np.random.PCG64(2026102903));nmc=100000;counts=np.zeros(136,dtype=np.int64)
 for start in range(0,nmc,1000):
  signs=rng.integers(0,2,size=(min(1000,nmc-start),26))*2-1
  nul=signs@x/26;counts+=(abs(nul)>=abs(mu)-1e-12).sum(0)
 p=(counts+1)/(nmc+1);adj=holm(p.tolist())
 # Independent frequency-weighted scalar recomputation for the first 100 replicates.
 err=0.
 for j in range(100):
  for c in range(136):err=max(err,abs(sum(int(freq[j,i])*float(x[i,c]) for i in range(26))/26-bs[j,c]))
 assert err<1e-10
 result=[]
 for j,(fam,l,m) in enumerate(names):
  result.append({'family':fam,'layer':l,'metric':m,'n_pairs':26,'mean_inst_minus_base':float(mu[j]),'pair_bootstrap_ci95':[float(bci[0,j]),float(bci[1,j])],'joint_136_exploratory_band95':[float(lo[j]),float(hi[j])],'mc_signflip_p_plus_one':float(p[j]),'holm_136_p':adj[j]})
 np.savez_compressed(D/'server_only_arrays.npz',pair_matrix=x,bootstrap_frequencies=freq,bootstrap_means=bs,mc_extreme_counts=counts)
 out={'status':'PASS','post_review':True,'selection_free_for_fixed_grid':True,'n_pairs_per_endpoint':26,'n_endpoints':136,'n_layers':17,'bootstrap_draws':10000,'all_draws_retained':True,'mc_signflip_draws':nmc,'mc_p_correction':'(extreme+1)/(100000+1)','joint_band_critical':q,'denominator_ranges':sepstats,'metrics':result,'limitations':['Existing forward outputs had been available before this CPU protocol; this is post-review sensitivity, not original preregistration.','No layer endpoint or pair is filtered on reselection validity; all fixed-grid endpoints are reported.','Eliminates choosing which measured grid layer to report in this analysis; original grid, directions and model families remain fixed.','Bootstrap interval conditions on the specified 26 names, checkpoints and fitted directions, not direction refitting, production training or independent model families.','Signflip assumes cluster-difference symmetry/exchangeability, not guaranteed by randomized training; Monte Carlo is not exhaustive.','Slopes use checkpoint/layer-specific fixed identity or competence separation, never a near-zero base slope ratio; see denominator ranges.','Max-standardized bootstrap band is exploratory simultaneous calibration over all136 endpoints, not an unconditional coverage theorem.']}
 publish(D/'AGGREGATE.json',out)
 publish(D/'VERIFICATION_RECEIPT.json',{'state':'PASS','frozen_sha256':sha(D/'FROZEN.json'),'aggregate_sha256':sha(D/'AGGREGATE.json'),'source_hashes_verified':True,'all26_pairs_all136_endpoints':True,'independent_scalar_maxerr':maxerr,'independent_bootstrap_first100_maxerr':err,'arrays_sha256':sha(D/'server_only_arrays.npz')})
 print(json.dumps({'status':'PASS','n_endpoints':136,'n_pairs':26,'joint_critical':q,'max_scalar_error':maxerr,'max_bootstrap_error':err}))
if __name__=='__main__':main()
