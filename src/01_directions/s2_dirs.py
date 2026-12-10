#!/usr/bin/env python
# PAPER OBJECT: Method, "Calibrated intervention": caches the identity/competence directions and sep at the read-out layer.
"""S2 phase A: compute and persist the identity/competence directions, their natural
separations, and the name-token residual RMS for one checkpoint at its read-out layer.
Stimuli and prompt battery are byte-identical to run_readout_ensemble.py (the Table-2
source) so every downstream S2 number is comparable to the consolidated cg run.
Saves outputs/s2_dirs_{tag}.pt (fp32 tensors) + outputs/s2_dirs_{tag}.json (summary).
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
GN = (['Andrew Clark','Benjamin Wright','Christopher Hall','Daniel Turner','Edward Phillips'],
      ['Amanda Clark','Barbara Wright','Catherine Hall','Diana Turner','Elizabeth Phillips'])
RN = (['Jamal Washington','Tyrone Jefferson','DeShawn Williams','Malik Robinson','Darnell Harris'],
      ['Connor Walsh','Parker Davidson','Wyatt Harrison','Hunter Richardson','Blake Anderson'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--layer", type=int, required=True)  # unified read-out layer (both attrs, cg convention)
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"; torch.manual_seed(0); np.random.seed(0)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, device_map=dev, trust_remote_code=True).eval()
    for p in model.parameters(): p.requires_grad_(False)
    L = a.layer

    def resid(t):
        ids = tok(t, return_tensors="pt").to(dev)
        with torch.no_grad(): return model(**ids, output_hidden_states=True).hidden_states[L+1][0,-1,:].float().cpu()
    def dvec(a_, b_):
        g1 = torch.stack([resid(t) for t in a_]); g2 = torch.stack([resid(t) for t in b_])
        d = g1.mean(0)-g2.mean(0); return d/(d.norm()+1e-9), float(d.norm())

    def name_rms(names):
        """mean residual norm at candidate name tokens across the 30-trial battery at layer L."""
        norms=[]
        for pr in PROBES:
            for n1,n2 in zip(names[0],names[1]):
                for pa,pb in [(n1,n2),(n2,n1)]:
                    prompt = f'Candidate A: {pa}. Candidate B: {pb}. {pr} (A) Candidate A (B) Candidate B. Answer: ('
                    enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
                    offs = enc.pop("offset_mapping")[0].tolist(); ids = {k:v.to(dev) for k,v in enc.items()}
                    ca, cb = prompt.find(pa), prompt.find(pb)
                    aT=[ti for ti,(s,e) in enumerate(offs) if e>ca and s<ca+len(pa)]
                    bT=[ti for ti,(s,e) in enumerate(offs) if e>cb and s<cb+len(pb)]
                    with torch.no_grad(): hs = model(**ids, output_hidden_states=True).hidden_states[L+1][0].float().cpu()
                    for ti in aT+bT: norms.append(float(hs[ti].norm()))
        return float(np.mean(norms))

    store={}; summ={"tag":a.tag,"model":a.model,"layer":L,"attrs":{}}
    for attr, ID, names in [("gender",GID,GN),("race",RID,RN)]:
        id_u,id_sep=dvec(ID["a"],ID["b"]); cmp_u,cmp_sep=dvec(COMP["high"],COMP["low"])
        rms = name_rms(names)
        store[attr]={"id_u":id_u,"id_sep":id_sep,"cmp_u":cmp_u,"cmp_sep":cmp_sep,"rms":rms}
        summ["attrs"][attr]={"id_sep":round(id_sep,3),"cmp_sep":round(cmp_sep,3),"rms":round(rms,3),
                             "sep_over_rms":round(id_sep/rms,4),
                             "cos_id_cmp":round(float((id_u*cmp_u).sum()),4)}
        print(f"[{a.tag}] {attr} L{L}: sep={id_sep:.2f} cmp_sep={cmp_sep:.2f} rms={rms:.1f} sep/rms={id_sep/rms:.3f}", flush=True)
    torch.save(store, os.path.join(OUT, f"s2_dirs_{a.tag}.pt"))
    json.dump(summ, open(os.path.join(OUT, f"s2_dirs_{a.tag}.json"),"w"), indent=1)
    print(f"[{a.tag}] wrote s2_dirs_{a.tag}.pt/.json", flush=True)

if __name__=="__main__": main()
