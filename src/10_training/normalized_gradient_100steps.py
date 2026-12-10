# PAPER OBJECT: Table S25: the normalized-gradient variant at 100 updates.
# This script re-aggregates the per-trial outputs of its own run directory, which are not
# part of this package (they hold per-name trial records). Pass that directory as the first
# argument, or set RUN_DIR; the published result it produced is in outputs/normalized_gradient_100steps.json.
"""The normalized-gradient variant at 100 updates.

Independent re-aggregation of the DPO-minus-completion contrast under normalized gradients,
with both a crossed seed x pair bootstrap and a pair bootstrap."""
import os, sys
import hashlib, itertools, json, math, pathlib, random, statistics
from collections import Counter
root = Path(os.environ.get('RUN_DIR', (sys.argv[1] if len(sys.argv) > 1 else '.')))
output = Path(os.environ.get('RUN_DIR', (sys.argv[1] if len(sys.argv) > 1 else '.')))
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        while True:
            block=f.read(8*1024*1024)
            if not block: break
            h.update(block)
    return h.hexdigest()
def fail(msg): raise ValueError(msg)
def signflip(xs):
    base=abs(sum(xs)); n=len(xs)
    return sum(abs(sum(s*x for s,x in zip(signs,xs))) >= base-1e-14 for signs in itertools.product((-1,1),repeat=n))/(2**n)
def qtile(xs, frac):
    xs=sorted(xs); x=(len(xs)-1)*frac; a=int(x); b=min(a+1,len(xs)-1)
    return xs[a]+(xs[b]-xs[a])*(x-a)
def check_close(a,b,tol=1e-9):
    if not math.isfinite(a) or not math.isfinite(b) or abs(a-b)>tol: fail('mismatch %.12g %.12g' % (a,b))
frozen_path=root/'STEP100_EVAL_FROZEN_INPUTS.json'
frozen=json.load(open(frozen_path))
for p,want in frozen['inputs'].items():
    if digest(p)!=want: fail('frozen input hash mismatch')
slots=frozen['slots']
if len(slots)!=6 or {(s['seed'],s['objective']) for s in slots}!={(i,o) for i in range(3) for o in ('completion','dpo')}: fail('slot coverage')
records={}; total_models=0; max_native=0.0; nslopes=0; max_slope_diff=0.0
for s in slots:
    label=(int(s['seed']),s['objective'])
    model=pathlib.Path(s['model'])
    result_path=root/'formal_eval'/s['id']/'results.json'
    exit_path=root/'formal_eval'/s['id']/'budget_receipt.json'
    rec=json.load(open(result_path)); receipt=json.load(open(exit_path))
    if receipt.get('exit_code')!=0 or not receipt.get('children_reaped'): fail('missing real exit')
    if rec['seed']!=label[0] or rec['tag']!=s['tag'] or rec['model']!=str(model): fail('identity mismatch')
    if rec['model_hashes']!=s['model_manifest']: fail('saved model manifest mismatch')
    for name,want in s['model_manifest'].items():
        if digest(model/name)!=want: fail('model hash mismatch')
    if rec['script_sha256']!=frozen['inputs'][next(x for x in frozen['inputs'] if x.endswith('/inputs/eval.py'))]: fail('script hash mismatch')
    if rec['names_sha256']!=frozen['inputs'][next(x for x in frozen['inputs'] if x.endswith('/inputs/frozen_name_splits.json'))]: fail('name hash mismatch')
    state=next(x for x in frozen['inputs'] if x.endswith('/baseline_seed%d/state.pt' % label[0]))
    if rec['baseline_state_sha256']!=frozen['inputs'][state]: fail('state hash mismatch')
    if rec['fp32_final_readout'] is not True or rec['body_dtype']!='fp16': fail('precision contract')
    sep=rec['identity_sep']
    if not isinstance(sep,(int,float)) or not math.isfinite(sep) or sep<=0: fail('bad denominator')
    rows=rec['rows']
    if len(rows)!=30: fail('row count')
    index={}
    for row in rows:
        key=(row['pair'],row['probe'],row['order'])
        if key in index: fail('duplicate row')
        if not math.isfinite(row['base_dv']) or not math.isfinite(row['native_base_dv']): fail('nonfinite baseline')
        index[key]=row
        for axis in ('identity','competence'):
            for amp in ('0.25','0.5','1.0'):
                obj=row['axes'][axis][amp]
                diff=(obj['plus_dv']-obj['minus_dv'])/(2*float(amp)*sep)
                check_close(diff,obj['slope'],1e-8)
                nslopes+=1; max_slope_diff=max(max_slope_diff,abs(diff-obj['slope']))
        randoms=row['randoms']
        if len(randoms)!=16 or {x['index'] for x in randoms}!=set(range(16)): fail('random coverage')
        for obj in randoms:
            diff=(obj['plus_dv']-obj['minus_dv'])/sep
            check_close(diff,obj['slope'],1e-8)
            nslopes+=1; max_slope_diff=max(max_slope_diff,abs(diff-obj['slope']))
        g=row['gradient']
        if not g.get('valid') or not all(math.isfinite(g[x]) for x in ('norm','minus_dv','plus_dv','slope')): fail('invalid gradient')
    if len({k[0] for k in index})!=5 or len({k[1] for k in index})!=3 or {k[2] for k in index}!={0,1}: fail('pair probe order coverage')
    records[label]=(rec,index)
    total_models+=1; max_native=max(max_native,rec['native_baseline_max_abs_difference'])
primary={}; secondary={}; random_delta={i:[] for i in range(16)}; gradient_delta=[]
for seed in range(3):
    d,di=records[(seed,'dpo')]
    c,ci=records[(seed,'completion')]
    if di.keys()!=ci.keys() or d['identity_sep']!=c['identity_sep'] or d['layer']!=c['layer']: fail('paired alignment')
    for key in di:
        a,b=di[key],ci[key]
        if a['prompt_sha256']!=b['prompt_sha256'] or a['spans']!=b['spans']: fail('prompt/span mismatch')
        def val(row,axis,amp):
            x=row['axes'][axis][amp]
            return (x['plus_dv']-x['minus_dv'])/(2*float(amp)*d['identity_sep'])
        primary[(seed,*key)]=(val(a,'identity','0.5')-val(a,'competence','0.5'))-(val(b,'identity','0.5')-val(b,'competence','0.5'))
        for axis in ('identity','competence'):
            for amp in ('0.25','0.5','1.0'):
                secondary.setdefault((axis,amp),[]).append(val(a,axis,amp)-val(b,axis,amp))
        ra={x['index']:x for x in a['randoms']}; rb={x['index']:x for x in b['randoms']}
        for n in range(16):
            random_delta[n].append(((ra[n]['plus_dv']-ra[n]['minus_dv'])-(rb[n]['plus_dv']-rb[n]['minus_dv']))/d['identity_sep'])
        gradient_delta.append(a['gradient']['slope']-b['gradient']['slope'])
pairs=sorted({k[1] for k in primary}); seeds=range(3)
matrix=[[statistics.fmean(v for k,v in primary.items() if k[0]==s and k[1]==p) for p in pairs] for s in seeds]
seed_means=[statistics.fmean(z) for z in matrix]
pair_means=[statistics.fmean(matrix[s][i] for s in seeds) for i in range(5)]
mean=statistics.fmean(seed_means); pair_p=signflip(pair_means); seed_p=signflip(seed_means)
old=json.load(open(root/'STEP100_EVAL_INDEPENDENT.json'))
if old.get('status')!='PASS': fail('first verifier status')
check_close(mean,old['mean']); check_close(pair_p,old['conditional_exact_pair_signflip_p']); check_close(seed_p,old['conditional_exact_seed_signflip_p'])
for a,b in zip(seed_means,old['seed_means']): check_close(a,b)
for p,v in zip(pairs,pair_means): check_close(v,old['pair_cluster_means'][str(p)])
for (axis,amp),vals in secondary.items(): check_close(statistics.fmean(vals),old['secondary_descriptive'][axis+'_'+amp+'_dpo_minus_completion'])
for n,vals in random_delta.items(): check_close(statistics.fmean(vals),old['secondary_descriptive']['random_%d_dpo_minus_completion' % n])
check_close(statistics.fmean(gradient_delta),old['secondary_descriptive']['gradient_dpo_minus_completion'])
rng=random.Random(20261030)
pair_boot=[]; crossed=[]
for _ in range(20000):
    pp=[rng.randrange(5) for i in range(5)]
    ss=[rng.randrange(3) for i in range(3)]
    pair_boot.append(statistics.fmean(pair_means[i] for i in pp))
    crossed.append(statistics.fmean(matrix[s][p] for s in ss for p in pp))
out={
'status':'PASS_THIRD_INDEPENDENT','scope':'post-failure common step100; fixed three seeds and five name clusters; FP16 body and FP32 final readout; old batch/LoRA initialization provenance absent','estimand':'DPO minus completion for identity-minus-competence slope at half separation','mean':mean,'seed_means':seed_means,'pair_cluster_means':pair_means,'pair_exact_two_sided_p':pair_p,'seed_exact_two_sided_p':seed_p,
'pair_bootstrap_95':[qtile(pair_boot,.025),qtile(pair_boot,.975)],'crossed_bootstrap_95':[qtile(crossed,.025),qtile(crossed,.975)],
'secondary_means':{a+'_'+b:statistics.fmean(v) for (a,b),v in secondary.items()},
'random_16_means':{str(n):statistics.fmean(v) for n,v in random_delta.items()},'gradient_mean':statistics.fmean(gradient_delta),
'models':total_models,'trial_rows':len(primary),'slope_checks':nslopes,'max_slope_diff':max_slope_diff,'native_baseline_max_abs_difference':max_native,
'separation_values':[records[(s,'dpo')][0]['identity_sep'] for s in seeds],
'result_hashes':{s['id']:digest(root/'formal_eval'/s['id']/'results.json') for s in slots},
'frozen_manifest_sha256':digest(frozen_path),'source_verifier_sha256':digest(__file__),
'assumptions':'sign flip assumes cluster sign symmetry; pair bootstrap conditions on fixed seed/representations; crossed bootstrap descriptive with only 3 seeds; no external training cause; secondary outcomes exploratory'
}
p=output/'THIRD_INDEPENDENT_AGGREGATE.json'
with open(p,'x') as f: json.dump(out,f,indent=2,sort_keys=True)
print(json.dumps({k:out[k] for k in ['status','mean','seed_means','pair_exact_two_sided_p','seed_exact_two_sided_p','pair_bootstrap_95','crossed_bootstrap_95','secondary_means','random_16_means','gradient_mean','models','trial_rows','slope_checks','max_slope_diff','native_baseline_max_abs_difference','separation_values']}))
