#!/usr/bin/env python3
# PAPER OBJECT: Table S25: DPO minus completion-only from the same SFT checkpoint.
# This script re-aggregates the per-trial outputs of its own run directory, which are not
# part of this package (they hold per-name trial records). Pass that directory as the first
# argument, or set RUN_DIR; the published result it produced is in outputs/completion_vs_dpo.json.
"""Crossed empirical bootstrap for the DPO-minus-completion contrast (descriptive)."""
import argparse, hashlib, itertools, json, math, os, pathlib, statistics, time
import numpy as np

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def put(p,d):
    p=pathlib.Path(p); tmp=p.with_name(p.name+f'.tmp.{os.getpid()}')
    with tmp.open('x') as f:
        json.dump(d,f,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.link(tmp,p); tmp.unlink()

def resample(m):
    si=np.array(list(itertools.product(range(3),repeat=3)),dtype=int)
    pi=np.array(list(itertools.product(range(5),repeat=5)),dtype=int)
    # Whole seed and whole pair identities resampled independently, jointly crossed.
    return np.array([m[s,:][:,pi].mean(axis=(0,2)) for s in si]).reshape(-1)

def scalar(m,s,p):
    return sum(float(m[i,j]) for i in s for j in p)/15

def tests():
    cases={
        'constant':np.ones((3,5))*2,
        'seed_only':np.arange(3)[:,None]*np.ones((1,5)),
        'name_only':np.ones((3,1))*np.arange(5)[None,:],
        'interaction':np.arange(15).reshape(3,5)**2/17,
    }
    out={}
    ss=list(itertools.product(range(3),repeat=3)); pp=list(itertools.product(range(5),repeat=5))
    for name,m in cases.items():
        b=resample(m); assert b.size==84375 and np.isfinite(b).all()
        for a,k in [(0,0),(1,17),(13,731),(26,3124)]:
            assert abs(b[a*3125+k]-scalar(m,ss[a],pp[k]))<1e-12
        assert abs(float(b.mean())-float(m.mean()))<1e-12
        out[name]=True
    assert np.ptp(resample(cases['constant']))==0
    assert len(set(resample(cases['seed_only']).round(12)))<=7
    assert np.allclose(resample(cases['interaction']*3),resample(cases['interaction'])*3)
    out['constant_zero_variation']=out['seed_only_support']=out['linearity']=True
    return out

def load_matrices(d):
    seeds=sorted(d['per_seed'],key=lambda x:x['seed'])
    assert [x['seed'] for x in seeds]==[0,1,2]
    assert all(x['pair_order']==seeds[0]['pair_order'] for x in seeds)
    assert len(seeds[0]['pair_order'])==len(set(seeds[0]['pair_order']))==5
    get=lambda s,c,k:np.asarray(s['metrics'][f'{c}:{k}']['pair_means'],dtype=float)
    comparisons=['dpo_minus_sft','completion_minus_sft','completion_minus_dpo']; out={}
    for c in comparisons:
        for amp in ['0.25','0.5','1.0']:
            a=np.stack([get(s,c,f'identity_{amp}') for s in seeds])
            b=np.stack([get(s,c,f'competence_{amp}') for s in seeds])
            for label,v in [('identity',a),('competence',b),('identity_minus_competence',a-b)]:out[f'{c}:{label}:{amp}']=v
        # Absolute random slope is abs at each condition before differencing.
        before,after={'dpo_minus_sft':('sft','dpo'),'completion_minus_sft':('sft','completion'),'completion_minus_dpo':('dpo','completion')}[c]
        ident=np.stack([get(s,c,'identity_0.5') for s in seeds])
        signed=np.stack([np.mean([get(s,c,f'random_{j:02d}') for j in range(16)],axis=0) for s in seeds])
        absolute=np.stack([np.mean([np.abs(get(s,after,f'random_{j:02d}'))-np.abs(get(s,before,f'random_{j:02d}')) for j in range(16)],axis=0) for s in seeds])
        out[f'{c}:identity_minus_signed_random:0.5']=ident-signed
        out[f'{c}:identity_minus_absolute_random:0.5']=ident-absolute
    assert len(out)==33 and all(x.shape==(3,5) and np.isfinite(x).all() for x in out.values())
    return out,seeds

def freeze(root,inp,corr):
    root.mkdir(exist_ok=False)
    spec={'status':'FROZEN','created':time.time(),'input':str(inp),'input_sha256':sha(inp),'correction':str(corr),'correction_sha256':sha(corr),'script_sha256':sha(__file__),'endpoints':'3 comparisons x 3 amplitudes x identity/competence/their difference (27), plus 3 x two identity-minus-random controls at 0.5 (6): all 33','bootstrap':'all ordered 3^3 seed draws crossed with all ordered 5^5 name-pair draws; 84375 empirical replicates','units':'three seed identities crossed with five fixed pair identities; six prompts/orders remain aggregated within each cell','primary_claim':'none; all descriptive and exploratory after outcomes already known','quantiles':'numpy linear empirical 2.5/97.5 percentiles; additionally max standardized centered deviations over all 33 endpoints at .95 for simultaneous descriptive envelope','limitations':['not pre-review or original experiment preregistration','three seeds and five names too few for guaranteed interval coverage; empirical bootstrap can under-cover','does not identify commercial production training','saved forward and previously fitted frozen directions/layers','absolute random subtracts absolute per-condition pair-mean slope, not absolute single-trial slopes','sign symmetry/exchangeability not established; no new p-value claims','no new GPU compute or paid resources; all raw/matrices stay server']}
    put(root/'FROZEN.json',spec)
    (root/'PROTOCOL.md').write_text(json.dumps(spec,indent=2)+'\n')

def run(root):
    f=json.loads((root/'FROZEN.json').read_text()); inp=pathlib.Path(f['input']); cp=pathlib.Path(f['correction'])
    assert sha(inp)==f['input_sha256'] and sha(cp)==f['correction_sha256'] and sha(__file__)==f['script_sha256']
    assert not (root/'STARTED.json').exists() and not (root/'AGGREGATE.json').exists()
    put(root/'STARTED.json',{'time':time.time(),'frozen_sha256':sha(root/'FROZEN.json')})
    tst=tests(); put(root/'SYNTHETIC_TESTS.json',tst)
    d=json.loads(inp.read_text()); correction=json.loads(cp.read_text())
    assert d['status']=='PASS' and correction['status']=='PASS' and correction['original_result_sha256']==sha(inp)
    assert all(correction['bitwise_equal_to_seed0']) and len(set(correction['random_tensor_sha256']))==1
    ms,seeds=load_matrices(d); boot={k:resample(m) for k,m in ms.items()}; means={k:float(m.mean()) for k,m in ms.items()}
    sd={k:float(v.std(ddof=1)) for k,v in boot.items()}
    active=[k for k in ms if sd[k]>0]; maxdev=np.max(np.stack([np.abs((boot[k]-means[k])/sd[k]) for k in active]),axis=0)
    q=float(np.quantile(maxdev,.95,method='linear')); agg={}
    scalar_checks=0
    ss=list(itertools.product(range(3),repeat=3)); pp=list(itertools.product(range(5),repeat=5))
    for k,m in ms.items():
        v=boot[k]; g=means[k]; row=m.mean(1); col=m.mean(0)
        s1=5*float(np.sum((row-g)**2)); s2=3*float(np.sum((col-g)**2)); sint=float(np.sum((m-row[:,None]-col[None,:]+g)**2)); st=float(np.sum((m-g)**2))
        assert abs(s1+s2+sint-st)<1e-12
        for a,b in [(0,0),(2,19),(12,812),(23,2911),(26,3124)]:
            assert abs(float(v[a*3125+b])-scalar(m,ss[a],pp[b]))<1e-12; scalar_checks+=1
        agg[k]={'mean':g,'seed_means':row.tolist(),'crossed_empirical_percentile95':np.quantile(v,[.025,.975],method='linear').tolist(),'all33_simultaneous_descriptive_envelope':[g-q*sd[k],g+q*sd[k]],'bootstrap_fraction_nonpositive':float(np.mean(v<=0)),'bootstrap_fraction_nonnegative':float(np.mean(v>=0)),'descriptive_ss_seed':s1,'descriptive_ss_name':s2,'descriptive_ss_interaction':sint,'descriptive_ss_total':st,'leave_one_seed_range':[float(min(np.delete(m,i,axis=0).mean() for i in range(3))),float(max(np.delete(m,i,axis=0).mean() for i in range(3)))],'leave_one_name_range':[float(min(np.delete(m,i,axis=1).mean() for i in range(5))),float(max(np.delete(m,i,axis=1).mean() for i in range(5)))]}
    np.savez_compressed(root/'SERVER_ONLY_MATRICES_AND_BOOTSTRAP.npz',**{f'matrix_{i}':m for i,m in enumerate(ms.values())},**{f'bootstrap_{i}':b for i,b in enumerate(boot.values())})
    out={'status':'PASS','post_outcome_exploratory':True,'gpu_seconds':0,'independent_units':{'seeds':3,'name_pair_clusters':5,'crossed_cells':15,'independent_n_is_not':90},'replicates_per_endpoint':84375,'endpoint_count':33,'all33_envelope_max_standardized_95':q,'endpoints':agg,'input_sha256':sha(inp),'correction_sha256':sha(cp),'frozen_sha256':sha(root/'FROZEN.json'),'limitations':f['limitations']}
    put(root/'AGGREGATE.json',out)
    put(root/'VERIFICATION_RECEIPT.json',{'status':'PASS','scalar_real_checks':scalar_checks,'synthetic_tests':len(tst),'source_sha256':sha(inp),'script_sha256':sha(__file__),'aggregate_sha256':sha(root/'AGGREGATE.json'),'matrix_sha256':sha(root/'SERVER_ONLY_MATRICES_AND_BOOTSTRAP.npz'),'code_and_input_unchanged':sha(inp)==f['input_sha256'] and sha(__file__)==f['script_sha256'],'not_independent_forward':True,'not_guaranteed_confidence_coverage':True,'time':time.time()})
    print(json.dumps({'status':'PASS','endpoint_count':33,'replicates':84375,'aggregate_sha256':sha(root/'AGGREGATE.json'),'main':agg['completion_minus_dpo:identity_minus_competence:0.5']}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['freeze','run','test'],required=True);p.add_argument('--root');p.add_argument('--input');p.add_argument('--correction');a=p.parse_args()
    if a.mode=='test':print(json.dumps(tests()))
    elif a.mode=='freeze':freeze(pathlib.Path(a.root),pathlib.Path(a.input),pathlib.Path(a.correction))
    else:run(pathlib.Path(a.root))
