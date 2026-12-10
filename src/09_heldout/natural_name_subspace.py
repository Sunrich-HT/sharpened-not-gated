#!/usr/bin/env python3
# PAPER OBJECT: Table S21: coupling along a natural name subspace (64 new pairs).
# This script re-aggregates the per-trial outputs of its own run directory, which are not
# part of this package (they hold per-name trial records). Pass that directory as the first
# argument, or set RUN_DIR; the published result it produced is in outputs/natural_name_subspace.json.
"""Conditional pair-cluster inference for the natural name subspace (64 new pairs)."""
import os
import argparse, hashlib, json, math, re, sys
from pathlib import Path
import numpy as np
ROOT=Path(os.environ.get('RUN_DIR', (sys.argv[1] if len(sys.argv) > 1 else '.')))
FAMILIES=('qwen','gemma'); FITS=('base','shared','instruct'); FRACS=('0.25','0.5','1.0')
RANDOM=tuple(f'random{i}' for i in range(20)); CONDITIONS=('learned','donor')+RANDOM
RNG_SEED=433462026; BOOT=10000; FLIPS=100000

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mean(xs): return float(np.mean(np.asarray(xs,dtype=np.float64)))
def finite(x): return isinstance(x,(int,float)) and math.isfinite(x)
def holm(p):
    out=[None]*len(p); last=0.
    for rank,i in enumerate(sorted(range(len(p)),key=lambda i:p[i])):
        last=max(last,min(1.,p[i]*(len(p)-rank)));out[i]=last
    return out

def stat(values,seed):
    a=np.asarray(values,dtype=np.float64); n=len(a); assert n>1 and np.isfinite(a).all()
    r=np.random.default_rng(seed); idx=r.integers(0,n,size=(BOOT,n)); b=a[idx].mean(axis=1)
    obs=float(a.mean()); r=np.random.default_rng(seed+1); exceeds=0
    for _ in range(10):
        signs=2*r.integers(0,2,size=(FLIPS//10,n))-1
        exceeds+=int(np.count_nonzero(np.abs(signs@a/n)>=abs(obs)-1e-14))
    return {'mean':obs,'ci95_percentile':[float(x) for x in np.quantile(b,[.025,.975])],
            'sign_flip_p_two_sided':(exceeds+1)/(FLIPS+1),'n_pairs':n}

def ratio(base,inst,seed):
    x=np.asarray(base,dtype=float);y=np.asarray(inst,dtype=float); assert np.isfinite(x).all() and np.isfinite(y).all()
    if x.mean()<=0:return {'base_mean':float(x.mean()),'instruct_mean':float(y.mean()),'ratio':None,'ci95_percentile':None,'reason':'nonpositive base mean'}
    rng=np.random.default_rng(seed);ix=rng.integers(0,len(x),size=(BOOT,len(x)));den=x[ix].mean(axis=1)
    if np.any(den<=0):return {'base_mean':float(x.mean()),'instruct_mean':float(y.mean()),'ratio':float(y.mean()/x.mean()),'ci95_percentile':None,'reason':'nonpositive bootstrap denominator'}
    z=y[ix].mean(axis=1)/den
    return {'base_mean':float(x.mean()),'instruct_mean':float(y.mean()),'ratio':float(y.mean()/x.mean()),'ci95_percentile':np.quantile(z,[.025,.975]).tolist()}

def validate_pair(b,i):
    assert b['schema']==i['schema']=='taskC-pair-eval-v1'
    assert b['checkpoint']=='base' and i['checkpoint']=='instruct' and b['pair']==i['pair']
    mb,mi=b['meta'],i['meta']
    for k in ('family','fit','split','q_sha256','input_sha256','protocol_sha256','script_sha256','core_sha256','selected_rank','test_pairs','random_count','direction_sha256'):
        assert mb[k]==mi[k],f'metadata mismatch {k}'
    assert mb['random_count']==20 and b['scale']==i['scale'] and finite(b['scale']) and b['scale']>0
    rb={r['source_male_a']:r for r in b['rows']};ri={r['source_male_a']:r for r in i['rows']}
    assert len(b['rows'])==len(i['rows'])==2 and set(rb)==set(ri)=={False,True}
    for role in (False,True):
        x,y=rb[role],ri[role]; assert x['sign']==y['sign']==(1 if role else -1)
        assert x['donor_pair'] is not None and x['donor_pair']==y['donor_pair']
        assert finite(x['separation']) and finite(y['separation']) and min(x['separation'],y['separation'])>=0
        for r in (x,y):
            d=r['oriented_coupling'];assert set(d)==set(CONDITIONS),(set(d),set(CONDITIONS))
            for c in CONDITIONS:
                assert set(d[c])==set(FRACS)
                assert all(finite(d[c][f]) for f in FRACS)
    return rb,ri

def analyze(data, allow_partial=False):
    """data maps (family,fit,split,pair) to {'base':doc,'instruct':doc}."""
    assert data; cells={}; pair_universes={}; pair_details=[]
    for (fam,fit,split,pair),d in sorted(data.items()):
        assert fam in FAMILIES and fit in FITS and set(d)=={'base','instruct'}
        b,i=d['base'],d['instruct'];rb,ri=validate_pair(b,i)
        assert b['pair']==pair and b['meta']['family']==fam and b['meta']['fit']==fit and b['meta']['split']==split
        assert pair in b['meta']['test_pairs']
        key=(fam,fit);pair_universes.setdefault(key,{})
        assert pair not in pair_universes[key],f'pair repeats in multiple test splits {key} {pair}'
        pair_universes[key][pair]=split
        rec={'family':fam,'fit':fit,'split':split,'pair':pair,
             'separation':{ck:mean([rows[o]['separation'] for o in (False,True)]) for ck,rows in [('base',rb),('instruct',ri)]},'fractions':{}}
        for f in FRACS:
            magnitude={}; signed={}
            for ck,rows in [('base',rb),('instruct',ri)]:
                magnitude[ck]={c:mean([abs(rows[o]['oriented_coupling'][c][f]) for o in (False,True)]) for c in CONDITIONS}
                signed[ck]={c:mean([rows[o]['oriented_coupling'][c][f] for o in (False,True)]) for c in CONDITIONS}
            rec['fractions'][f]={'magnitude':magnitude,'signed_text_role':signed}
        pair_details.append(rec);cells.setdefault(key,[]).append(rec)
    expected_cells={(f,t) for f in FAMILIES for t in FITS}
    assert set(cells)<=expected_cells and (allow_partial or set(cells)==expected_cells),'incomplete 6-cell family'
    universe=next(iter(pair_universes.values()))
    assert len(universe)>=3 and len(set(universe.values()))==3
    assert all(x==universe for x in pair_universes.values()),'pair/split assignment differs between cells'
    out=[];nstat=0
    def s(v):
        nonlocal nstat
        nstat+=1;return stat(v,RNG_SEED+2*nstat)
    for fam in FAMILIES:
      for fit in FITS:
        if (fam,fit) not in cells:continue
        records=cells[(fam,fit)];cell={'family':fam,'fit':fit,'n_pairs':len(records),'n_by_split':{str(k):sum(r['split']==k for r in records) for k in sorted(set(universe.values()))},'fractions':{}}
        x=[r['separation']['base'] for r in records];y=[r['separation']['instruct'] for r in records]
        cell['separation']=ratio(x,y,RNG_SEED+973);cell['separation']['difference']=s(np.array(y)-np.array(x))
        for f in FRACS:
          val={m:{ck:{c:[r['fractions'][f][m][ck][c] for r in records] for c in CONDITIONS} for ck in ('base','instruct')} for m in ('magnitude','signed_text_role')}
          row={}
          for metric,v in val.items():
            b=v['base'];i=v['instruct']; learned=np.array(i['learned'])-np.array(b['learned']);donor=np.array(i['donor'])-np.array(b['donor'])
            rs=np.array([np.array(i[c])-np.array(b[c]) for c in RANDOM]); rd=rs.mean(axis=0)
            row[metric]={'learned_base':mean(b['learned']),'learned_instruct':mean(i['learned']),'learned_difference':s(learned),
              'random_base':mean([mean(b[c]) for c in RANDOM]),'random_instruct':mean([mean(i[c]) for c in RANDOM]),'random_difference':s(rd),
              'donor_base':mean(b['donor']),'donor_instruct':mean(i['donor']),'donor_difference':s(donor),
              'learned_minus_random_difference':s(learned-rd),'learned_minus_donor_difference':s(learned-donor),
              'random_seed_differences':{c:float(rs[j].mean()) for j,c in enumerate(RANDOM)}}
          cell['fractions'][f]=row
        out.append(cell)
    if set(cells)==expected_cells:
        h=holm([v['fractions']['0.5']['magnitude']['learned_minus_random_difference']['sign_flip_p_two_sided'] for v in out])
        for c,p in zip(out,h):c['fractions']['0.5']['magnitude']['learned_minus_random_difference']['holm6_p']=p
    return {'schema':'taskC-analysis-v1','status':'complete','config':{'bootstrap_draws':BOOT,'sign_flip_draws':FLIPS,'random_seed':RNG_SEED,'holm_family':'six family x fit cells, magnitude, fraction 0.5',
      'pair_cluster':'each pair appears in one held-out split; model fits fixed','sign_flip_assumption':'pair-level contrast null distribution is symmetric; Monte Carlo add-one two-sided',
      'magnitude':'per-trial absolute oriented slope, then average orders within pair','text_role_signed':'already oriented by source role, then average orders within pair',
      'random':'20 matched rank random Q, seed average within each pair','separation_ratio':'ratio of mean instruct to mean base per-pair projected displacement norms'},'cells':out},pair_details

def selftest():
    docs={}
    for fam in FAMILIES:
     for fit in FITS:
      for pair in range(9):
       split=pair//3; meta={'family':fam,'fit':fit,'split':split,'q_sha256':'q','input_sha256':'i','protocol_sha256':'p','script_sha256':'s','core_sha256':'core','direction_sha256':'d','selected_rank':1,'test_pairs':list(range(split*3,(split+1)*3)),'random_count':20}
       ck={}
       for ckpt in ('base','instruct'):
        rows=[]
        for o in (True,False):
         slope=(1. if ckpt=='base' else 3.)
         couplings={c:{f:(1 if o else -1)*(slope if c=='learned' else (0.5 if ckpt=='base' else 1.0)) for f in FRACS} for c in CONDITIONS}
         rows.append({'source_male_a':o,'sign':1 if o else -1,'donor_pair':20,'separation':1. if ckpt=='base' else 2.,'oriented_coupling':couplings})
        ck[ckpt]={'schema':'taskC-pair-eval-v1','checkpoint':ckpt,'meta':meta.copy(),'pair':pair,'scale':1.,'rows':rows}
       docs[(fam,fit,split,pair)]=ck
    # Control the computational load while testing the same code paths.
    global BOOT,FLIPS
    old=(BOOT,FLIPS);BOOT,FLIPS=100,100
    z,detail=analyze(docs)
    partial,_=analyze({k:v for k,v in docs.items() if k[:2]==('qwen','base')},allow_partial=True)
    assert len(partial['cells'])==1 and 'holm6_p' not in partial['cells'][0]['fractions']['0.5']['magnitude']['learned_minus_random_difference']
    BOOT,FLIPS=old
    assert len(z['cells'])==6 and len(detail)==54
    for c in z['cells']:
     v=c['fractions']['0.5']['magnitude'];assert abs(v['learned_difference']['mean']-2)<1e-12
     assert abs(v['random_difference']['mean']-.5)<1e-12 and abs(v['learned_minus_random_difference']['mean']-1.5)<1e-12
     assert c['separation']['ratio']==2 and 0<=v['learned_minus_random_difference']['holm6_p']<=1
     assert c['fractions']['0.5']['signed_text_role']['learned_difference']['mean']==0
    assert holm([.01,.04,.02])==[.03,.04,.04]
    broken=docs[('qwen','base',0,0)]['instruct']['rows'][0]['oriented_coupling'].pop('random0')
    try:validate_pair(**{'b':docs[('qwen','base',0,0)]['base'],'i':docs[('qwen','base',0,0)]['instruct']});raise RuntimeError('missing random not rejected')
    except AssertionError:pass
    print(json.dumps({'status':'PASS','checks':'6 cells; per-trial abs; random paired delta; separation; Holm; missing random rejection','synthetic_only':True}))

def main():
    p=argparse.ArgumentParser();p.add_argument('--selftest',action='store_true');p.add_argument('--partial',action='store_true');p.add_argument('--protocol-hash');p.add_argument('--output',type=Path);args=p.parse_args()
    if args.selftest:selftest();return
    assert args.protocol_hash and re.fullmatch(r'[0-9a-f]{64}',args.protocol_hash)
    assert (ROOT/'PROTOCOL.md').is_file() and sha(ROOT/'PROTOCOL.md')==args.protocol_hash
    assert (ROOT/'PROTOCOL.sha256').read_text().split()[0]==args.protocol_hash
    assert args.output and args.output.resolve().parent==ROOT and args.output.name.startswith('analysis_')
    assert not args.output.exists()
    pattern=re.compile(r'experiment_eval_(qwen|gemma)_(base|shared|instruct)_split(\d+)_(base|instruct)_pair(\d+)\.json$');data={};hashes={}
    for path in sorted(ROOT.glob('experiment_eval_*_pair*.json')):
        m=pattern.fullmatch(path.name);assert m,path.name
        fam,fit,sp,ck,pair=m.groups();d=json.loads(path.read_text());assert d['meta']['protocol_sha256']==args.protocol_hash
        key=(fam,fit,int(sp),int(pair));assert ck not in data.setdefault(key,{})
        data[key][ck]=d;hashes[path.name]=sha(path)
    inputs=ROOT/'experiment_inputs.json'; expected_input_sha=sha(inputs); inp=json.loads(inputs.read_text())
    splits=inp['splits']; assert set(splits)=={'0','1','2'}
    expected={(int(sp),int(pair)) for sp,values in splits.items() for pair in values['test']}
    assert len(expected)==sum(len(v['test']) for v in splits.values())
    expected_pairs=[pair for sp,pair in expected];assert len(set(expected_pairs))==len(expected_pairs)
    incomplete={};complete={}
    for fam in FAMILIES:
      for fit in FITS:
        label=f'{fam}:{fit}';problem=[]
        present={(sp,pair) for f,t,sp,pair in data if (f,t)==(fam,fit)}
        missing=expected-present;extra=present-expected
        if missing:problem.append({'missing_pair_files':sorted([list(v) for v in missing])})
        if extra:problem.append({'unexpected_pair_files':sorted([list(v) for v in extra])})
        seen_meta={}
        for sp,pair in sorted(expected & present):
            d=data[(fam,fit,sp,pair)]
            if set(d)!={'base','instruct'}:problem.append({'split':sp,'pair':pair,'missing_checkpoint':sorted({'base','instruct'}-set(d))});continue
            try:
                validate_pair(d['base'],d['instruct'])
                assert d['base']['meta']['input_sha256']==expected_input_sha
                meta=d['base']['meta'];assert set(meta['test_pairs'])==set(splits[str(sp)]['test'])
                identity=(meta['q_sha256'],meta['direction_sha256'],meta['selected_rank'],d['base']['scale'],meta['script_sha256'],meta['core_sha256'])
                if sp not in seen_meta:
                    seen_meta[sp]=identity
                    tag=f'{fam}_{fit}_split{sp}'
                    assert sha(ROOT/f'experiment_train_{tag}_selected.pt')==meta['q_sha256']
                    assert sha(ROOT/f'experiment_directions_{tag}.pt')==meta['direction_sha256']
                    assert sha(ROOT/'experiment_eval.py')==meta['script_sha256']
                    assert sha(ROOT/'experiment_core.py')==meta['core_sha256']
                else:assert seen_meta[sp]==identity,'inconsistent split artifacts'
            except (AssertionError,KeyError,TypeError,ValueError,OSError) as e:
                problem.append({'split':sp,'pair':pair,'invalid':str(e)[:500]})
        if problem:incomplete[label]=problem
        else:
            for sp,pair in sorted(expected):complete[(fam,fit,sp,pair)]=data[(fam,fit,sp,pair)]
    assert args.partial or not incomplete, f'incomplete cells: {incomplete}'
    if complete:result,details=analyze(complete,allow_partial=args.partial)
    else:result={'schema':'taskC-analysis-v1','cells':[]};details=[]
    result['status']='partial' if incomplete else 'complete'
    result['incomplete_cells']=incomplete;result['holm6_complete']=not incomplete
    result['protocol_sha256']=args.protocol_hash;result['input_hashes']=hashes;result['analysis_sha256']=sha(__file__)
    detail_path=args.output.with_name(args.output.stem+'_pairs.json');assert not detail_path.exists()
    detail_path.write_text(json.dumps({'schema':'taskC-pair-analysis-v1','protocol_sha256':args.protocol_hash,'pairs':details},indent=2,allow_nan=False)+'\n')
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':result['status'],'cells':len(result['cells']),'aggregate':str(args.output),'pairs':str(detail_path)}))
if __name__=='__main__':main()
