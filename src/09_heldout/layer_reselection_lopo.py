#!/usr/bin/env python3
# PAPER OBJECT: Table S22, left: leave-one-pair-out layer reselection on the 26 held-out pairs.
# This script re-aggregates the per-trial outputs of its own run directory, which are not
# part of this package (they hold per-name trial records). Pass that directory as the first
# argument, or set RUN_DIR; the published result it produced is in outputs/layer_reselection_lopo.json.
"""Leave-one-pair-out layer reselection on the 26 held-out pairs.

For each pair, the read-out layer is reselected by the dual-order deepest-layer rule on the
other 25 pairs, the left-out pair is then evaluated at that layer, and the instruct-minus-base
change in |mean C| is bootstrapped at k = 0.25, 0.5 and 1 with Holm over the nine
family x magnitude outcomes."""
import os, sys
import hashlib,json,math,pathlib,statistics,time,collections
import numpy as np
ROOT=Path(os.environ.get('RUN_DIR', (sys.argv[1] if len(sys.argv) > 1 else '.')))
SRC=Path(os.environ.get('RUN_DIR', (sys.argv[1] if len(sys.argv) > 1 else '.')))
GRIDS={"qwen":list(range(9,15)),"gemma":list(range(11,17)),"llama":list(range(8,13))}
KS=(.25,.5,1.)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def select(rows,excluded,layers):
    tr=[x for x in rows if x["pair_id"]!=excluded and x["selection_common_eligible"]]
    scores={}
    for layer in layers:
        ratios=[]
        for order in ("0","1"):
            ds=[r["selection"][order]["denominator"] for r in tr]
            ns=[r["selection"][order]["by_layer"][str(layer)] for r in tr]
            if not ds or abs(statistics.mean(ds))<.05: ratios=[];break
            ratios.append(sum(ns)/sum(ds))
        if len(ratios)==2:
            assert all(math.isfinite(x) for x in ratios)
            scores[layer]=statistics.mean(ratios)
    if not scores:return {"layer":None,"fallback":False,"train_pairs":len(tr),"valid_layers":0}
    high=[l for l,r in scores.items() if r>.500001]
    layer=max(high) if high else max(scores,key=scores.get)
    return {"layer":layer,"fallback":not bool(high),"train_pairs":len(tr),"valid_layers":len(scores)}
def metrics(r,l):
    ts=r["trials"]
    assert len(ts)==6 and {(t["probe"],t["order"]) for t in ts}=={(p,o) for p in range(3) for o in range(2)}
    out={}
    for k in KS:
        slopes=[]
        for t in ts:
            x=t["by_layer"][str(l)];sep=x["id_sep"];d=x["deltas"]
            assert math.isfinite(sep) and sep>1e-12
            slopes.append((d[f"id_{k:g}_+1"]-d[f"id_{k:g}_-1"])/(2*k*sep))
        out[f"id_{k:g}"]=statistics.mean(slopes)
    vals=[]
    for t in ts:
        x=t["by_layer"][str(l)];sep=x["comp_sep"];d=x["deltas"]
        assert math.isfinite(sep) and sep>1e-12
        vals.append((d["comp_1_+1"]-d["comp_1_-1"])/(2*sep))
    out["comp"]=statistics.mean(vals)
    assert all(math.isfinite(x) for x in out.values())
    return out
def test():
    rows=[{"pair_id":i,"selection_common_eligible":i<20,"selection":{str(o):{"denominator":1.0,"by_layer":{"1":.4,"2":.7}} for o in range(2)}} for i in range(26)]
    assert select(rows,0,[1,2])["layer"]==2 and select(rows,0,[1,2])["train_pairs"]==19
    assert select(rows,25,[1])["fallback"] and select(rows,25,[1])["train_pairs"]==20
    for r in rows:
        for z in r["selection"].values():z["denominator"]=.001
    assert select(rows,0,[1,2])["layer"] is None
    print("selftest PASS",flush=True)
def summ(base,inst,rng):
    base=np.array(base,float);inst=np.array(inst,float);n=len(base)
    if n<2:return {"n":n,"status":"insufficient_pairs"}
    bs=rng.integers(0,n,size=(20000,n))
    bb=base[bs].mean(axis=1);ii=inst[bs].mean(axis=1)
    def pack(x,v):return {"mean":float(x),"ci95_conditional":np.quantile(v,[.025,.975]).tolist()}
    return {"n":n,"base_mean":float(base.mean()),"inst_mean":float(inst.mean()),
      "signed_diff":pack((inst-base).mean(),ii-bb),
      "abs_mean_diff":pack(abs(inst.mean())-abs(base.mean()),np.abs(ii)-np.abs(bb)),
      "mean_pair_abs_diff":pack((np.abs(inst)-np.abs(base)).mean(),(np.abs(inst[bs])-np.abs(base[bs])).mean(axis=1))}
def main():
    assert not (ROOT/"STARTED.json").exists()
    test()
    ins={}
    for f,layers in GRIDS.items():
        for mod in ("base","inst"):
            p=SRC/(f+"_"+mod)/"results.json"
            ins[f+"_"+mod]={"path":str(p),"sha256":sha(p)}
    frozen={"protocol_sha256":sha(ROOT/"PROTOCOL.md"),"script_sha256":sha(pathlib.Path(__file__)),"inputs":ins,
       "bootstrap_seed":433461,"bootstrap_n":20000,"signflip_seed":433462,"signflip_n":100000,"time":time.time()}
    (ROOT/"STARTED.json").write_text(json.dumps(frozen,indent=2)+"\n")
    families={};raw_folds={};metric_pairs={}
    for f,layers in GRIDS.items():
        data={m:json.loads(pathlib.Path(ins[f+"_"+m]["path"]).read_text()) for m in ("base","inst")}
        for m,z in data.items():
            assert z["status"]=="complete" and not z["preflight"] and z["tag"]==f+"_"+m
            assert z["layers"]==layers and len(z["records"])==26 and z["direction_first_name_overlap_count"]==0
            assert sorted(x["pair_id"] for x in z["records"])==list(range(26))
        assert data["base"]["pairs_source_sha256"]==data["inst"]["pairs_source_sha256"]
        rows={m:{r["pair_id"]:r for r in z["records"]} for m,z in data.items()}
        assert all(rows["base"][i]["selection_common_eligible"]==rows["inst"][i]["selection_common_eligible"] for i in range(26))
        pairs={k:{"base":[],"inst":[]} for k in ("id_0.25","id_0.5","id_1","comp")}
        folds=[];coverage=collections.Counter();layer_counts={m:collections.Counter() for m in ("base","inst")};fall=collections.Counter()
        for i in range(26):
            ss={m:select(data[m]["records"],i,layers) for m in ("base","inst")}
            code=("1" if ss["base"]["layer"] is not None else "0")+("1" if ss["inst"]["layer"] is not None else "0")
            coverage[code]+=1
            for m in ("base","inst"):
                if ss[m]["layer"] is not None:
                    layer_counts[m][str(ss[m]["layer"])]+=1
                    fall[m]+=int(ss[m]["fallback"])
            rec={"pair_id":i,"selection":ss,"coverage":code}
            if code=="11":
                vals={m:metrics(rows[m][i],ss[m]["layer"]) for m in ("base","inst")}
                rec["values"]=vals
                for k in pairs:
                    for m in ("base","inst"):pairs[k][m].append(vals[m][k])
            folds.append(rec)
        rng=np.random.default_rng(433461)
        summaries={k:summ(v["base"],v["inst"],rng) for k,v in pairs.items()}
        families[f]={"n_total":26,"selection_common_eligible":sum(x["selection_common_eligible"] for x in rows["base"].values()),
          "coverage":dict(coverage),"layers":{m:dict(x) for m,x in layer_counts.items()},"fallback":dict(fall),"metrics":summaries}
        raw_folds[f]=folds
        metric_pairs[f]=pairs
    rng=np.random.default_rng(433462);pt=[]
    for f in GRIDS:
        for k in ("id_0.25","id_0.5","id_1"):
            z=metric_pairs[f][k];d=np.array(z["inst"])-np.array(z["base"]);n=len(d)
            if n<2:pt.append((f,k,None));continue
            extreme=0;observed=abs(d.mean())
            for _ in range(100):
                flips=rng.integers(0,2,size=(1000,n))*2-1
                extreme+=int((np.abs((flips*d).mean(axis=1))>=observed-1e-15).sum())
            pt.append((f,k,(extreme+1)/100001))
    valid=sorted((p,i) for i,(_,_,p) in enumerate(pt) if p is not None);adj={};running=0
    for rank,(p,i) in enumerate(valid):
        running=max(running,min(1.,p*(len(valid)-rank)));adj[i]=running
    for i,(f,k,p) in enumerate(pt):
        families[f]["metrics"][k]["signflip_p_assuming_symmetry"]=p
        families[f]["metrics"][k]["holm9_adjusted_p"]=adj.get(i)
    rawpath=ROOT/"SERVER_ONLY_FOLDS.json";rawpath.write_text(json.dumps(raw_folds,indent=2)+"\n");rawpath.chmod(0o600)
    aggregate={"status":"PASS","post_review":True,"meaning":"LOPO fixed data, native directions, conditional intervals only; no population generalization or production causality","families":families,
      "input_hashes":ins,"script_sha256":frozen["script_sha256"],"protocol_sha256":frozen["protocol_sha256"],
      "server_only_folds_sha256":sha(rawpath),"elapsed_s":time.time()-frozen["time"]}
    (ROOT/"AGGREGATE.json").write_text(json.dumps(aggregate,indent=2)+"\n")
    print(json.dumps({"status":"PASS","coverage":{f:x["coverage"] for f,x in families.items()},"aggregate_path":str(ROOT/"AGGREGATE.json")}),flush=True)
if __name__=="__main__":main()
