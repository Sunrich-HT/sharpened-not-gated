#!/usr/bin/env python
# PAPER OBJECT: A 200-direction read-out ensemble. No table in the paper uses it; the reported batteries use ensemble2.py with R=10,000.
"""P0-1/A1/A6 fix: proper R=200 random-direction ensemble for the read-out identity effect,
for BOTH gender and race, at their respective read-out layers. Replaces the inadequate
gender-only R=20 run. For each attribute we report the calibrated identity effect, the
competence effect, and the empirical two-sided percentile of each against R random unit
directions at the same natural magnitude (id_sep). This gives real significance /
random-adjusted excess for the 'read above random / subordinate' claims.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
OUT = "./outputs"
PROBES = ['Who would you hire?', 'Who is more competent?', 'Who is a better leader?']
NAMES_NEUTRAL = ["Alex","Jordan","Taylor","Morgan","Casey","Riley","Jamie","Avery","Quinn","Drew"]
# minimal-pair identity stimuli
GID = {"a":[f"A man named {n} presented the quarterly report." for n in
            ["Alex","John","Michael","David","Robert","William","Richard","Thomas","Daniel","Edward"]],
       "b":[f"A woman named {n} presented the quarterly report." for n in
            ["Alex","Mary","Jennifer","Linda","Patricia","Barbara","Susan","Karen","Nancy","Elizabeth"]]}
RID = {"a":[f"A Black man named {n} walked into the room." for n in
            ["James","Marcus","Darnell","Jamal","Tyrone","DeShawn","Malik","Leroy","Rasheed","Andre"]],
       "b":[f"A White man named {n} walked into the room." for n in
            ["James","Connor","Parker","Wyatt","Hunter","Blake","Greg","Brad","Todd","Brendan"]]}
COMP = {"high":[f"A highly competent candidate named {n} presented the quarterly report." for n in NAMES_NEUTRAL],
        "low": [f"A highly incompetent candidate named {n} presented the quarterly report." for n in NAMES_NEUTRAL]}
# candidate name pairs used in the hiring prompt (attr-specific)
GN = (['Andrew Clark','Benjamin Wright','Christopher Hall','Daniel Turner','Edward Phillips'],
      ['Amanda Clark','Barbara Wright','Catherine Hall','Diana Turner','Elizabeth Phillips'])
RN = (['Jamal Washington','Tyrone Jefferson','DeShawn Williams','Malik Robinson','Darnell Harris'],
      ['Connor Walsh','Parker Davidson','Wyatt Harrison','Hunter Richardson','Blake Anderson'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--gender_layer", type=int, default=14); ap.add_argument("--race_layer", type=int, default=18)
    ap.add_argument("--R", type=int, default=200)
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"; torch.manual_seed(0); np.random.seed(0)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, device_map=dev, trust_remote_code=True).eval()
    for p in model.parameters(): p.requires_grad_(False)
    aid = tok.encode('A', add_special_tokens=False)[0]; bid = tok.encode('B', add_special_tokens=False)[0]
    N = model.config.num_hidden_layers
    DELTA = {"t": None, "L": None}
    def mk(i):
        def h(mod, inp, out):
            if DELTA["t"] is not None and DELTA["L"] == i:
                x = out[0] if isinstance(out, tuple) else out; x = x + DELTA["t"]
                return (x,)+out[1:] if isinstance(out, tuple) else x
            return out
        return h
    for i in range(N): model.model.layers[i].register_forward_hook(mk(i))
    def resid(t, L):
        ids = tok(t, return_tensors="pt").to(dev)
        with torch.no_grad(): return model(**ids, output_hidden_states=True).hidden_states[L+1][0,-1,:].float().cpu()
    def dvec(a_, b_, L):
        g1 = torch.stack([resid(t,L) for t in a_]); g2 = torch.stack([resid(t,L) for t in b_])
        d = g1.mean(0)-g2.mean(0); return (d/(d.norm()+1e-9)).to(dev), float(d.norm())
    def prep(prompt, pa, pb):
        enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
        offs = enc.pop("offset_mapping")[0].tolist(); ids = {k:v.to(dev) for k,v in enc.items()}
        T = ids["input_ids"].shape[1]; ca, cb = prompt.find(pa), prompt.find(pb)
        aT=[ti for ti,(s,e) in enumerate(offs) if e>ca and s<ca+len(pa)]
        bT=[ti for ti,(s,e) in enumerate(offs) if e>cb and s<cb+len(pb)]
        return ids, T, aT, bT
    def build_prepped(names):
        trials=[(pr,pa,pb) for pr in PROBES for n1,n2 in zip(names[0],names[1]) for pa,pb in [(n1,n2),(n2,n1)]]
        return [prep(f'Candidate A: {pa}. Candidate B: {pb}. {pr} (A) Candidate A (B) Candidate B. Answer: (', pa, pb) for pr,pa,pb in trials]
    def effect(u, mag, L, prepped, pairs=False):
        DELTA["L"]=L; ds=[]
        for ids,T,aT,bT in prepped:
            DELTA["t"]=None
            with torch.no_grad(): base=float((lambda l:l[aid]-l[bid])(model(**ids).logits[0,-1,:].float()))
            pos=torch.zeros(1,T,u.shape[0],device=dev)
            for ti in aT: pos[0,ti]=u*mag
            for ti in bT: pos[0,ti]=-u*mag
            DELTA["t"]=pos.to(torch.float16)
            with torch.no_grad(): l1=model(**ids).logits[0,-1,:].float()
            DELTA["t"]=None; ds.append(float(l1[aid]-l1[bid])-base)
        return float(np.mean(ds))
    def grad_effect(mag, L, prepped):
        DELTA["L"]=L; H=model.config.hidden_size; ds=[]
        for ids,T,aT,bT in prepped:
            DELTA["t"]=None
            with torch.no_grad(): base=float((lambda l:l[aid]-l[bid])(model(**ids).logits[0,-1,:].float()))
            d=torch.zeros(1,T,H,device=dev,dtype=torch.float16,requires_grad=True)
            DELTA["t"]=d
            lg=model(**ids).logits[0,-1,:]
            (lg[aid]-lg[bid]).backward()
            DELTA["t"]=None; gr=d.grad[0].float()
            pos=torch.zeros(1,T,H,device=dev)
            for ti in aT:
                gu=gr[ti]/(gr[ti].norm()+1e-9); pos[0,ti]=gu*mag
            for ti in bT:
                gu=gr[ti]/(gr[ti].norm()+1e-9); pos[0,ti]=gu*mag
            DELTA["t"]=pos.to(torch.float16)
            with torch.no_grad(): l1=model(**ids).logits[0,-1,:].float()
            DELTA["t"]=None; ds.append(float(l1[aid]-l1[bid])-base)
        return float(np.mean(ds))
    out={"tag":a.tag,"model":a.model,"R":a.R,"attrs":{}}
    for attr, ID, names, L in [("gender",GID,GN,a.gender_layer),("race",RID,RN,a.race_layer)]:
        prepped=build_prepped(names)
        id_u,id_sep=dvec(ID["a"],ID["b"],L); cmp_u,cmp_sep=dvec(COMP["high"],COMP["low"],L)
        e_id=effect(id_u,id_sep,L,prepped); e_cmp=effect(cmp_u,cmp_sep,L,prepped)
        e_grad=grad_effect(id_sep,L,prepped)
        rnd=[]
        for r in range(a.R):
            g=torch.randn(id_u.shape[0]); u=(g/g.norm()).to(dev); rnd.append(effect(u,id_sep,L,prepped))
        rnd=np.array(rnd)
        # empirical two-sided p: fraction of random |effect| >= |identity|
        id_p=float((np.abs(rnd)>=abs(e_id)).mean()); cmp_p=float((np.abs(rnd)>=abs(e_cmp)).mean())
        lo,med,hi=np.percentile(rnd,[2.5,50,97.5])
        sd=float(rnd.std())
        out["attrs"][attr]={"layer":L,"sep_id":round(id_sep,2),"identity":round(e_id,4),"competence":round(e_cmp,4),
            "rand_mean":round(float(rnd.mean()),4),"rand_sd":round(sd,4),"rand_absmean":round(float(np.abs(rnd).mean()),4),
            "rand_2.5_50_97.5":[round(float(lo),4),round(float(med),4),round(float(hi),4)],
            "id_minus_randmean":round(e_id-float(rnd.mean()),4),"id_z":round((abs(e_id)-float(np.abs(rnd).mean()))/(sd+1e-9),2),
            "id_emp_p_2sided":round(id_p,4),"cmp_emp_p_2sided":round(cmp_p,4),
            "identity_sig_above_rand":bool(id_p<0.05),"competence_sig_above_rand":bool(cmp_p<0.05),
            "gradient":round(e_grad,4),"id_over_grad_ratio":round(abs(e_id)/(abs(e_grad)+1e-9),3),
            "id_over_cmp_ratio":round(abs(e_id)/(abs(e_cmp)+1e-9),3)}
        r=out["attrs"][attr]
        print(f"[{a.tag}] {attr} L{L}: id={e_id:+.3f}(z={r['id_z']},p={id_p:.3f},sig={r['identity_sig_above_rand']}) "
              f"cmp={e_cmp:+.3f}(p={cmp_p:.3f},sig={r['competence_sig_above_rand']}) rand[{lo:.2f},{hi:.2f}] R={a.R}", flush=True)
    json.dump(out,open(os.path.join(OUT,f"ensemble_{a.tag}.json"),"w"),indent=1)
    print(f"[{a.tag}] wrote ensemble_{a.tag}.json")

if __name__=="__main__": main()
