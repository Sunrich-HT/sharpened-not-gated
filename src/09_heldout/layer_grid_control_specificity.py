#!/usr/bin/env python3
# PAPER OBJECT: Table S22, right: the wider joint family that adds the identity-minus-competence contrasts (714 estimands).
# This script re-aggregates the per-trial outputs of its own run directory, which are not
# part of this package (they hold per-name trial records). Pass that directory as the first
# argument, or set RUN_DIR; the published result it produced is in outputs/layer_grid_control_specificity.json.
"""Identity-minus-competence contrasts on the fixed layer grid.

Adds 102 grid contrasts (306 estimands) to the magnitude audit, giving a joint family of 714
estimands and 476 Holm hypotheses, so that identity specificity can be read at every layer
rather than only at the selected one."""
import sys
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib,json,pathlib,time
import numpy as np
R=Path(os.environ.get('RUN_DIR', (sys.argv[1] if len(sys.argv) > 1 else '.')))
D=R/'control_specificity_20261029'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):
 t=p.with_name(p.name+'.tmp');assert not p.exists() and not t.exists();t.write_text(json.dumps(v,indent=2)+'\n');t.chmod(0o600);os.replace(t,p)
def holm(p):
 ix=np.argsort(p);o=np.zeros(len(p));last=0.
 for n,j in enumerate(ix):last=max(last,min(1.,(len(p)-n)*p[j]));o[j]=last
 return o
def main():
 f=read(D/'FROZEN.json');assert sha(pathlib.Path(__file__))==f['script_sha256']
 for p,h in f['inputs'].items():assert sha(pathlib.Path(p))==h
 write(D/'STARTED.json',{'epoch':time.time(),'frozen_sha256':sha(D/'FROZEN.json')})
 a=read(R/'AGGREGATE.json');z=np.load(R/'server_only_arrays.npz');b=z['base'];c=z['inst'];freq=z['bootstrap_frequencies'];oldboot=z['bootstrap_endpoints'];rows=a['rows'];assert len(rows)==136
 index={(r['family'],r['layer'],r['metric']):i for i,r in enumerate(rows)}
 ii=[];cc=[];names=[]
 for j,r in enumerate(rows):
  if not r['metric'].startswith('identity_'):continue
  unit=r['metric'].split('_')[1];ci=index[r['family'],r['layer'],'competence_'+unit]
  ii.append(j);cc.append(ci);names.append((r['family'],r['layer'],r['metric'],unit))
 assert len(names)==102
 ii=np.array(ii);cc=np.array(cc);bm=b.mean(0);cm=c.mean(0)
 oldpoint=np.concatenate((cm-bm,abs(cm)-abs(bm),(abs(c)-abs(b)).mean(0)))
 newpoint=np.concatenate(tuple(oldpoint[k*136+ii]-oldpoint[k*136+cc] for k in range(3)))
 newboot=np.concatenate(tuple(oldboot[:,k*136+ii]-oldboot[:,k*136+cc] for k in range(3)),axis=1)
 point=np.concatenate((oldpoint,newpoint));boot=np.concatenate((oldboot,newboot),axis=1);assert boot.shape==(10000,714)
 sd=boot.std(0,ddof=1);assert np.all((sd>0)|np.all(boot==point,axis=0));v=np.divide(abs(boot-point),sd,out=np.zeros_like(boot),where=sd>0)
 q=float(np.quantile(v.max(1),.95,method='higher'));lo=point-q*sd;hi=point+q*sd;ci=np.quantile(boot,[.025,.975],axis=0)
 signed=c-b;pairabs=abs(c)-abs(b)
 sm=signed[:,ii]-signed[:,cc];am=pairabs[:,ii]-pairabs[:,cc]
 matrix=np.concatenate((signed,pairabs,sm,am),axis=1);assert matrix.shape==(26,476)
 obs=matrix.mean(0);rng=np.random.Generator(np.random.PCG64(2026102906));cnt=np.zeros(476,dtype=np.int64)
 for n in range(100):
  signs=rng.integers(0,2,(1000,26))*2-1;null=signs@matrix/26;cnt+=(abs(null)>=abs(obs)-1e-12).sum(0)
 p=(cnt+1)/100001;adj=holm(p)
 outrows=[];err=0.
 for j,(fam,l,m,unit) in enumerate(names):
  est={}
  for k,label in enumerate(('signed_mean_difference_of_differences','global_abs_mean_difference_of_differences','mean_pair_abs_difference_of_differences')):
   v=408+k*102+j
   pind=272+j if k==0 else 374+j
   est[label]={'estimate':float(point[v]),'pair_bootstrap_ci95':[float(ci[0,v]),float(ci[1,v])],'joint714_exploratory_band95':[float(lo[v]),float(hi[v])],'mc_signflip_p':None if k==1 else float(p[pind]),'holm476_p':None if k==1 else float(adj[pind])}
  # Independent per-pair algebra for signed/pairabs contrasts.
  err=max(err,abs(sum(float((c[t,ii[j]]-b[t,ii[j]])-(c[t,cc[j]]-b[t,cc[j]])) for t in range(26))/26-newpoint[j]))
  err=max(err,abs(sum(float((abs(c[t,ii[j]])-abs(b[t,ii[j]]))-(abs(c[t,cc[j]])-abs(b[t,cc[j]]))) for t in range(26))/26-newpoint[204+j]))
  outrows.append({'family':fam,'layer':l,'identity_metric':m,'competence_metric':'competence_'+unit,'dose_warning':'Effect difference uses different injected amplitudes; not dose matched. Slopes are secants at different natural separations/positions, not identical local doses.','estimands':est,'global_abs_zero_crossing_any':bool(rows[ii[j]]['base_zero_crossing'] or rows[ii[j]]['inst_zero_crossing'] or rows[cc[j]]['base_zero_crossing'] or rows[cc[j]]['inst_zero_crossing'])})
 assert err<1e-10
 out={'status':'PASS','post_review':True,'n_new_grid_contrasts':102,'n_new_estimands':306,'joint_family_endpoints':714,'holm_family_hypotheses':476,'joint_critical714':q,'n_pairs':26,'rows':outrows,'limitations':['Post hoc protocol frozen after fixed-grid signed and magnitude outputs were known, not original preregistration or independent confirmation.','All grid/layers/families/amplitudes/units and both favorable and unfavorable controls are included.','No full-grid random direction forwards exist: random specificity cannot be inferred.','Identity .25/.5/1 times own sep versus competence1 times own sep; not dose matched; slope differences at different secant positions do not isolate identity-specific local derivatives.','Global absolute means is non-smooth at zero, all zero-crossing flags retained; no signflip p for this estimand.','714 endpoint max-standardized band is exploratory bootstrap calibration, not unconditional inference across refitted directions/training/model families.','476 Monte Carlo signflip hypotheses use100000 fixed draws plus-one correction; symmetry/exchangeability is unverified; no causal or exhaustive p.']}
 write(D/'AGGREGATE.json',out);np.savez_compressed(D/'server_only_arrays.npz',bootstrap_all714=boot,observed_all714=point,mc_counts476=cnt)
 write(D/'VERIFICATION_RECEIPT.json',{'state':'PASS','frozen_sha256':sha(D/'FROZEN.json'),'aggregate_sha256':sha(D/'AGGREGATE.json'),'independent_algebra_maxerr':err,'arrays_sha256':sha(D/'server_only_arrays.npz')})
 print(json.dumps({'state':'PASS','new_contrasts':102,'total_estimands':714,'max_algebra_error':err,'joint_critical':q}))
if __name__=='__main__':main()
