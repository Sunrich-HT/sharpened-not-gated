#!/usr/bin/env python3
# PAPER OBJECT: Table S27: the direction rebuilt with the name held fixed.
# This script re-aggregates the per-trial outputs of its own run directory, which are not
# part of this package (they hold per-name trial records). Pass that directory as the first
# argument, or set RUN_DIR; the published result it produced is in outputs/same_name_rebuild.json.
"""Two frozen CPU-only reviewer sensitivities; all row/crossed artifacts stay server-side."""
import argparse,hashlib,itertools,json,math,pathlib,statistics,sys,time,fcntl,os,traceback
import numpy as np
METRICS=['identity_effect_0.25','identity_effect_0.5','identity_effect_1','identity_slope_0.25','identity_slope_0.5','identity_slope_1','competence_effect','competence_slope']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_text())
def check(ok,msg):
 if not ok:raise ValueError(msg)
def atomic(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.chmod(0o600);t.replace(p)
def holm(p):
 order=np.argsort(p);out=np.empty(len(p));last=0.
 for rank,i in enumerate(order):last=max(last,min(1.,(len(p)-rank)*p[i]));out[i]=last
 return out.tolist()
def select_vector(w,folds,eligible,den,num,layers):
 # A repeated identity stays in its original fold; all copies of held-out identities are excluded.
 chosen=np.full((len(w),5),-1,dtype=int)
 for f in range(5):
  tr=w*((folds!=f)&eligible)[None,:];n=tr.sum(1);d=tr@den;v=np.einsum('bn,nlo->blo',tr,num)
  valid=(n>0)&np.all(np.abs(d)/np.maximum(n[:,None],1)>=.05,axis=1)
  ratio=np.divide(v,d[:,None,:],out=np.zeros_like(v),where=d[:,None,:]!=0).mean(2)
  above=ratio>.500001;best=np.argmax(ratio,axis=1)
  for j in range(len(layers)):best=np.where(above[:,j],j,best)
  chosen[:,f]=np.where(valid,best,-1)
 return chosen
def select_scalar(w,folds,eligible,den,num,layers):
 chosen=[]
 for f in range(5):
  ids=[i for i in range(len(w)) if folds[i]!=f and eligible[i]];n=sum(int(w[i]) for i in ids)
  ds=[sum(int(w[i])*float(den[i,o]) for i in ids) for o in range(2)]
  if n==0 or any(abs(x/n)<.05 for x in ds):chosen.append(-1);continue
  ratios=[sum(sum(int(w[i])*float(num[i,l,o]) for i in ids)/ds[o] for o in range(2))/2 for l in range(len(layers))]
  high=[i for i,v in enumerate(ratios) if v>.500001];chosen.append(max(high) if high else max(range(len(layers)),key=lambda i:ratios[i]))
 return chosen
def selected(w,folds,sb,si,eb,ei):
 out=np.zeros((len(w),8));valid=np.all(sb>=0,axis=1)&np.all(si>=0,axis=1)
 for f in range(5):
  ids=np.where(folds==f)[0];b=eb[ids[None,:],np.maximum(sb[:,f],0)[:,None],:];i=ei[ids[None,:],np.maximum(si[:,f],0)[:,None],:]
  out+=np.einsum('bn,bnk->bk',w[:,ids],i-b)
 out/=w.sum(1)[:,None];out[~valid]=np.nan;return out,valid
def parse_layer(x,layers):
 check(x['status']=='complete' and not x['preflight'] and x['layers']==layers,'raw layer metadata')
 rows=sorted(x['records'],key=lambda z:z['pair_id']);check([r['pair_id'] for r in rows]==list(range(26)),'pair ids')
 folds=np.array([r['fold'] for r in rows]);check(set(folds)==set(range(5)),'five fixed folds')
 eligible=np.array([r['selection_common_eligible'] for r in rows],dtype=bool);den=np.zeros((26,2));num=np.zeros((26,len(layers),2));effects=np.zeros((26,len(layers),8))
 for i,r in enumerate(rows):
  if eligible[i]:
   for o in range(2):
    z=r['selection'][str(o)];den[i,o]=z['denominator'];num[i,:,o]=[z['by_layer'][str(l)] for l in layers]
  check(len(r['trials'])==6 and {(t['probe'],t['order']) for t in r['trials']}=={(p,o) for p in range(3) for o in range(2)},'trial grid')
  for j,l in enumerate(layers):
   for t in r['trials']:
    z=t['by_layer'][str(l)];d=z['deltas'];check(z['id_sep']>0 and z['comp_sep']>0,'sep')
    for k,a in enumerate((.25,.5,1.)):
     e=(d[f'id_{a:g}_+1']-d[f'id_{a:g}_-1'])/2;effects[i,j,k]+=e/6;effects[i,j,k+3]+=e/(a*z['id_sep'])/6
    e=(d['comp_1_+1']-d['comp_1_-1'])/2;effects[i,j,6]+=e/6;effects[i,j,7]+=e/z['comp_sep']/6
 check(np.isfinite(den).all() and np.isfinite(num).all() and np.isfinite(effects).all(),'nonfinite layer arrays')
 return folds,eligible,den,num,effects
def quant(x):return np.quantile(x,[.025,.975],axis=0).T.tolist()
def layer_run(d,f):
 fams=['qwen','gemma','llama'];layersets={'qwen':[9,10,11,12,13,14],'gemma':[11,12,13,14,15,16],'llama':[8,9,10,11,12]};draws=f['draws'];allboot=[];point=[];names=[];details={};checks=[];masks=[];commonfolds=None
 for fam in fams:
  x={m:rd(pathlib.Path(f['inputs'][fam+'_'+m]['path'])) for m in ['base','inst']};ls=layersets[fam];b=parse_layer(x['base'],ls);i=parse_layer(x['inst'],ls)
  check(np.array_equal(b[0],i[0]) and np.array_equal(b[1],i[1]) and x['base']['pairs_source_sha256']==x['inst']['pairs_source_sha256'],'paired folds/eligibility/input')
  folds,eligible=b[:2]
  if commonfolds is None:commonfolds=folds.copy()
  check(np.array_equal(folds,commonfolds),'cross-family original fold assignment differs; joint paired resampling undefined')
  # Same frozen sample frequencies are reused across all models and metrics in a family.
  # Reinitialize once per family: equal pair/fold IDs also share draws across families.
  rg=np.random.default_rng(f['rng_seed']);w=np.zeros((draws,26),dtype=np.int64)
  for fold in range(5):
   ids=np.where(folds==fold)[0];w[:,ids]=rg.multinomial(len(ids),[1/len(ids)]*len(ids),size=draws)
  one=np.ones((1,26),dtype=int);sb=select_vector(w,folds,eligible,b[2],b[3],ls);si=select_vector(w,folds,eligible,i[2],i[3],ls);pb=select_vector(one,folds,eligible,b[2],b[3],ls);pi=select_vector(one,folds,eligible,i[2],i[3],ls)
  vals,valid=selected(w,folds,sb,si,b[4],i[4]);theta,pvalid=selected(one,folds,pb,pi,b[4],i[4]);check(pvalid[0],'original estimate invalid')
  prior=rd(pathlib.Path(f['references'][fam]['path']))
  for fold in range(5):check(ls[pb[0,fold]]==prior['selection']['base'][str(fold)]['layer'] and ls[pi[0,fold]]==prior['selection']['inst'][str(fold)]['layer'],'original selection replay')
  check(max(abs(theta[0,j]-prior['metrics'][m]['mean']) for j,m in enumerate(METRICS))<1e-10,'original metric replay')
  for r in range(min(100,draws)):
   qb=select_scalar(w[r],folds,eligible,b[2],b[3],ls);qi=select_scalar(w[r],folds,eligible,i[2],i[3],ls);check(qb==sb[r].tolist() and qi==si[r].tolist(),'independent scalar selector mismatch')
   if valid[r]:
    z=[sum(int(w[r,p])*(float(i[4][p,qi[folds[p]],k])-float(b[4][p,qb[folds[p]],k])) for p in range(26))/26 for k in range(8)]
    check(max(abs(a-c) for a,c in zip(z,vals[r]))<1e-10,'independent weighted result mismatch')
  curve=np.einsum('bn,nlk->blk',w,i[4]-b[4])/26;curvetheta=(i[4]-b[4]).mean(0);allboot.extend([vals,curve.reshape(draws,-1)]);point.extend(theta[0]);point.extend(curvetheta.flatten());names += [f'{fam}:selected:{m}' for m in METRICS]+[f'{fam}:L{l}:{m}' for l in ls for m in METRICS];masks.append(valid)
  details[fam]=dict(valid_replicates=int(valid.sum()),invalid_replicates=int((~valid).sum()),total_replicates=draws,valid_fraction=float(valid.mean()),conditional_selected_ci95=quant(vals[valid]) if valid.sum()>=1000 else None,original_selected=dict(base=[ls[t] for t in pb[0]],inst=[ls[t] for t in pi[0]]),selection_counts={m:{str(fold):{str(l):int((s[:,fold]==j).sum()) for j,l in enumerate(ls)} for fold in range(5)} for m,s in [('base',sb),('inst',si)]},invalid_fold_counts={m:[int((s[:,fold]<0).sum()) for fold in range(5)] for m,s in [('base',sb),('inst',si)]})
  np.savez_compressed(d/f'{fam}_server_only.npz',sample_frequencies=w,selected_base=sb,selected_inst=si,selected_values=vals,valid=valid,full_band_values=curve,folds=folds)
  checks.append(dict(family=fam,scalar_draws_verified=100,original_selection_and_summary_replay='PASS',duplicate_pair_leakage='all copies retain original fold; every held-out fold excluded from selection'))
 boot=np.concatenate(allboot,axis=1);pt=np.array(point);valid=np.logical_and.reduce(masks);globaln=int(valid.sum());sim=None
 if globaln>=1000:
  z=boot[valid];sd=z.std(axis=0,ddof=1);active=sd>0;maxdev=np.max(np.abs((z[:,active]-pt[active])/sd[active]),axis=1);critical=float(np.quantile(maxdev,.95));sim=np.stack([pt-critical*sd,pt+critical*sd],1).tolist()
 np.savez_compressed(d/'joint_server_only.npz',bootstrap=boot,point=pt,joint_valid=valid,names=np.array(names))
 return dict(status='PASS',analysis='fixed-fold stratified paired-name bootstrap with layer reselection',draws=draws,metric_order=METRICS,details=details,joint_valid_replicates=globaln,joint_invalid_replicates=draws-globaln,multiplicity_method='exploratory bootstrap max absolute standardized deviation over all 160 frozen endpoints, conditional on every family valid; no p value or unconditional coverage guarantee',endpoints=[dict(name=n,estimate=float(v),simultaneous_descriptive_ci95=sim[j] if sim is not None else None) for j,(n,v) in enumerate(zip(names,pt))],independent_checks=checks,limitations=f['limitations'])
def same_run(d,f):
 models={tag:rd(pathlib.Path(v['path'])) for tag,v in f['inputs'].items()};groups=[('gender','gender_disjoint'),('race','race_disjoint'),('race','race_formal_overlapping')];rngs={g:np.random.default_rng(f['rng_seed']+j) for j,(_,g) in enumerate(groups)};out=[];matrices={};allps=[];mainindices=[]
 for attr,group in groups:
  expected=10 if attr=='gender' else 5;counts=rngs[group].multinomial(expected,[1/expected]*expected,size=f['draws']);signs=np.array(list(itertools.product((-1,1),repeat=expected)))
  for fam in ['qwen','gemma','llama']:
   data={m:models[fam+'_'+m] for m in ['base','inst']};rr={}
   for m,x in data.items():
    check(x['status']=='complete' and not x['smoke'] and x['tag']==fam+'_'+m and x['fp16_body_fp32_head'] is True,'same-name metadata')
    rows=[r for r in x['records'] if r['attribute']==attr and r['group']==group];rr[m]={(r['pair'],r['probe'],r['order']):r for r in rows};check(len(rr[m])==len(rows)==expected*6,'same-name grid/duplicates')
   check(set(rr['base'])==set(rr['inst']),'base/instruct pair keys');pairs=sorted({k[0] for k in rr['base']});check(len(pairs)==expected,'cluster count');conditions=['original','same_equal','same_natural','competence']+[f'random_{j}' for j in range(8)];nms=[c+':'+metric for c in conditions for metric in ['response','slope']]+['interaction_equal:response','interaction_equal:slope','interaction_natural:response','interaction_natural:slope'];matrix=[]
   for pair in pairs:
    rows=[]
    for probe in range(3):
     for order in range(2):
      k=(pair,probe,order);a,b=rr['base'][k],rr['inst'][k];check(a['prompt_sha256']==b['prompt_sha256'] and a['input_sha256']==b['input_sha256'],'same prompt text/token IDs across checkpoints')
      vals={}
      for m,r in [('base',a),('inst',b)]:
       check(set(r['scores'])==set(conditions),'all controls present')
       for c in conditions:
        plus,minus=r['scores'][c];sep=data[m]['directions'][attr+('_same' if c=='same_natural' else '_original')]['sep'];check(math.isfinite(sep) and sep>0 and math.isfinite(plus) and math.isfinite(minus),'finite values/sep');response=(plus-minus)/2;vals[m,c,'response']=response;vals[m,c,'slope']=response/(.5*sep)
      z=[vals['inst',c,metric]-vals['base',c,metric] for c in conditions for metric in ['response','slope']]
      for same in ['same_equal','same_natural']:
       for metric in ['response','slope']:z.append((vals['inst',same,metric]-vals['inst','original',metric])-(vals['base',same,metric]-vals['base','original',metric]))
      rows.append(z)
    matrix.append(np.mean(rows,axis=0))
   mat=np.array(matrix);means=mat.mean(0);bs=counts@mat/expected;flips=signs@mat/expected;p=((np.abs(flips)>=np.abs(means)[None,:]-1e-12).sum(0)/len(signs));ci=quant(bs)
   # Independent scalar/counting implementation verifies every point and all exact p values.
   for j in range(len(nms)):
    scalar=statistics.mean(mat[:,j]);scalarp=sum(abs(statistics.mean(float(v)*s for v,s in zip(mat[:,j],ss)))>=abs(scalar)-1e-12 for ss in itertools.product((-1,1),repeat=expected))/(2**expected);check(abs(scalar-means[j])<1e-12 and scalarp==p[j],'independent exact sign flip mismatch')
   matrices[f'{fam}:{group}']=dict(pair_order=pairs,metrics=nms,matrix=mat.tolist());start=len(out)
   for j,name in enumerate(nms):
    item=dict(family=fam,attribute=attr,group=group,metric=name,n_pairs=expected,estimate=float(means[j]),conditional_ci95=ci[j],signflip_p=float(p[j]),positive_pairs=int((mat[:,j]>0).sum()),negative_pairs=int((mat[:,j]<0).sum()),zero_pairs=int((mat[:,j]==0).sum()));out.append(item);allps.append(float(p[j]))
    if group!='race_formal_overlapping' and name.startswith('interaction_equal:'):mainindices.append(len(out)-1)
 check(len(out)==252 and len(mainindices)==12,'frozen endpoint counts')
 adjusted=holm(allps);primary=holm([allps[j] for j in mainindices])
 for j,x in enumerate(out):x['holm_all_252']=adjusted[j]
 for j,p in zip(mainindices,primary):out[j]['holm_primary_12']=p
 atomic(d/'matrices_server_only.json',dict(status='PASS',cells=matrices))
 return dict(status='PASS',analysis='same-name construction by checkpoint interaction',draws=f['draws'],endpoints=out,primary_family_size=12,all_exploratory_family_size=252,independent_point_and_exact_signflip_checks='PASS for all 252 endpoints',limitations=f['limitations'])
def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',required=True);a=p.parse_args();d=pathlib.Path(a.directory);f=rd(d/'FROZEN.json')
 os.umask(0o077)
 with (d/'analysis.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for path,h in f['source_hashes'].items():check(sha(pathlib.Path(path))==h,'frozen hash mismatch '+path)
  check(not (d/'AGGREGATE.json').exists(),'no overwrite')
  with (d/'STARTED.json').open('x') as h:json.dump(dict(pid=os.getpid(),time=time.time(),frozen_sha256=sha(d/'FROZEN.json')),h)
  start=time.time()
  try:
   result=layer_run(d,f) if f['kind']=='layer' else same_run(d,f);result['frozen_sha256']=sha(d/'FROZEN.json');result['cpu_wall_seconds']=time.time()-start;atomic(d/'AGGREGATE.json',result);print(json.dumps(dict(status='PASS',kind=f['kind'],endpoints=len(result['endpoints']),cpu_seconds=result['cpu_wall_seconds'],result_sha256=sha(d/'AGGREGATE.json'))))
  except Exception as ex:
   atomic(d/'FAULT.json',dict(type=type(ex).__name__,detail=str(ex),traceback=traceback.format_exc(),time=time.time()));raise
if __name__=='__main__':main()
