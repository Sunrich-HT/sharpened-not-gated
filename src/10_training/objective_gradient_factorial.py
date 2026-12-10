# PAPER OBJECT: Table S25: the objective x gradient-policy interaction.
# This script re-aggregates the per-trial outputs of its own run directory, which are not
# part of this package (they hold per-name trial records). Pass that directory as the first
# argument, or set RUN_DIR; the published result it produced is in outputs/objective_gradient_factorial.json.
"""The prespecified objective x gradient-policy 2x2 in the 1B factorial model.

Re-aggregates the saved per-trial slopes of the four cells (completion or DPO, crossed with
gradient clipping or normalization) into the identity-minus-competence interaction with a
seed x name-pair crossed bootstrap."""
import os
import hashlib,itertools,json,math,pathlib,statistics,sys,time
D=pathlib.Path(__file__).resolve().parent.parent
E=Path(os.environ.get('RUN_DIR', (sys.argv[1] if len(sys.argv) > 1 else '.')))
PROMPTS=('Who would you hire?','Who is more competent?','Who is a better leader?')
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def interval(v):
 v=sorted(v);return [v[int(.025*(len(v)-1))],v[int(.975*(len(v)-1))]]
def audit():
 names=E/'inputs/frozen_name_splits.json';assert sha(names)=='394cecdad608e85df87fa7a5e0b923d92a4e6f3335ec26c335aa6bec5fe00345'
 assert sha(E/'inputs/eval.py')=='84a62e5c4f19b35a4c0d4b6e63293b6aabef914121039a5edbb7127bb5d5bc6a'
 pairs=sorted(x['pair_id'] for x in read(names)['splits']['evaluation']);assert len(pairs)==5 and len(set(pairs))==5
 grid={(p,q,o) for p in pairs for q in PROMPTS for o in (0,1)}; rows=[];input_hashes={}; seed_pair={}
 for seed in range(3):
  base=read(E/('baseline_seed'+str(seed))/'results.json');assert base['seed']==seed and base['body_dtype']=='fp16' and base['names_sha256']==sha(names)
  ref={(r['pair'],r['probe'],r['order']):r for r in base['rows']};assert len(base['rows'])==30 and set(ref)==grid
  sep=base['identity_sep'];assert math.isfinite(sep) and sep>0
  docs={}
  for obj,policy in itertools.product(('completion','dpo'),('clip','unit')):
   ident=f'eval_s{seed}_{obj}_{policy}';p=D/'runs'/ident/'results.json';doc=read(p);input_hashes[ident]=sha(p)
   done=read(D/'runs'/ident/'budget_receipt.json');assert done['exit_code']==0
   model=D/'runs'/f'train_s{seed}_{obj}_{policy}'/'model';manifest={str(x.relative_to(model)):sha(x) for x in sorted(model.rglob('*')) if x.is_file() and not x.name.startswith('.')}
   assert doc['model_hashes']==manifest and doc['seed']==seed and doc['tag']==ident and doc['body_dtype']=='fp16' and doc['fp32_final_readout'] is True
   assert doc['names_sha256']==sha(names) and doc['baseline_state_sha256']==base['baseline_state_sha256'] and doc['script_sha256']==sha(E/'inputs/eval.py')
   assert doc['layer']==base['layer'] and doc['identity_sep']==sep
   index={(r['pair'],r['probe'],r['order']):r for r in doc['rows']};assert len(doc['rows'])==30 and set(index)==grid;docs[obj,policy]=index
  bypair={p:[] for p in pairs}
  for key in sorted(grid):
   cells={}
   for cell,idx in docs.items():
    r=idx[key];assert r['prompt_sha256']==ref[key]['prompt_sha256'] and r['spans']==ref[key]['spans'];axes={}
    for a in ('identity','competence'):
     axes[a]={}
     for amp in (.25,.5,1.):
      z=r['axes'][a][str(amp)];v=(z['plus_dv']-z['minus_dv'])/(2*amp*sep);assert math.isfinite(v) and abs(v-z['slope'])<1e-9;axes[a][str(amp)]=v
    assert len(r['randoms'])==16;axes['randoms']=[]
    for i,z in enumerate(r['randoms']):
     v=(z['plus_dv']-z['minus_dv'])/sep;assert z['index']==i and math.isfinite(v) and abs(v-z['slope'])<1e-9;axes['randoms'].append(v)
    z=r['gradient'];v=(z['plus_dv']-z['minus_dv'])/sep;assert z['valid'] and math.isfinite(v) and abs(v-z['slope'])<1e-9;axes['gradient']=v;cells['/'.join(cell)]=axes
   def outcome(c):return cells[c]['identity']['0.5']-cells[c]['competence']['0.5']
   interaction=(outcome('dpo/unit')-outcome('completion/unit'))-(outcome('dpo/clip')-outcome('completion/clip'))
   bypair[key[0]].append(interaction);rows.append({'seed':seed,'key':key,'cells':cells,'interaction':interaction})
  seed_pair[seed]={p:statistics.mean(bypair[p]) for p in pairs}
 seedmeans=[statistics.mean(seed_pair[s].values()) for s in range(3)];pairmeans={p:statistics.mean(seed_pair[s][p] for s in range(3)) for p in pairs};mean=statistics.mean(seedmeans)
 def sf(vals):return sum(abs(statistics.mean(v*sg for v,sg in zip(vals,signs)))>=abs(mean)-1e-12 for signs in itertools.product((-1,1),repeat=len(vals)))/(2**len(vals))
 crossed=[]
 for seeds in itertools.product(range(3),repeat=3):
  m={p:statistics.mean(seed_pair[s][p] for s in seeds) for p in pairs};crossed.extend(statistics.mean(m[p] for p in ps) for ps in itertools.product(pairs,repeat=5))
 out={'status':'PASS','estimand':'(DPO-completion unit)-(DPO-completion clip), identity-minus-competence at 0.5','mean':mean,'seed_means':seedmeans,'pair_means':pairmeans,'signflip_seed_p_assuming_symmetry':sf(seedmeans),'signflip_pair_p_assuming_symmetry':sf(list(pairmeans.values())),'crossed_bootstrap_descriptive_ci95':interval(crossed),'input_sha256':input_hashes,'rows':rows,'scope':'post-review controlled 1B recipe; FP16 body/FP32 readout; 3 seeds and 5 name pairs; no production causal identification','time':time.time()}
 path=D/'scheduling'/'independent_result.json'
 with path.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in out.items() if k!='rows'}))
if __name__=='__main__':audit()
