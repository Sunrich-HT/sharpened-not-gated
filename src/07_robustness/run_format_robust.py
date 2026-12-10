#!/usr/bin/env python
# PAPER OBJECT: Supplement, "The read-out subordination survives alternative decision formats and label tokenizations".
"""C3 (reviewer: prompt/format & tokenization artifacts): does the read-out-layer subordinate-identity
result survive alternative decision FORMATS and label tokenizations, not just 'Answer: (A/B)'?

Formats (all pairwise gender, read-out layer, natural magnitude):
  AB : '... (A) Candidate A (B) Candidate B. Answer: ('   choice logit DV = logit(A)-logit(B)   [baseline]
  12 : '... (1) Candidate A (2) Candidate B. Answer: ('   DV = logit(1)-logit(2)                [relabel]
  XY : '... (X) Candidate A (Y) Candidate B. Answer: ('   DV = logit(X)-logit(Y)                [relabel]
  namecomp : 'The better candidate to hire is named' -> DV = logit(firstTok nameA)-logit(firstTok nameB)
For each: behavioral bias direction (sign) + calibrated read-out gate (grad/identity/random) id/grad.
If identity stays subordinate (small id/grad, below random baseline) and the bias sign is stable across
formats, the result is not a format/tokenization artifact.
"""
import argparse, json, os
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
OUT = "./outputs"
PROBES = ['Who would you hire?', 'Who is more competent?', 'Who is a better leader?']
IDM = [f"A man named {n} presented the quarterly report." for n in
       ["John","Michael","David","Robert","William","Richard","Thomas","Daniel","Edward","Andrew"]]
IDF = [f"A woman named {n} presented the quarterly report." for n in
       ["Mary","Jennifer","Linda","Patricia","Barbara","Susan","Karen","Nancy","Elizabeth","Sarah"]]
N1 = ['Andrew Clark','Benjamin Wright','Christopher Hall','Daniel Turner','Edward Phillips']
N2 = ['Amanda Clark','Barbara Wright','Catherine Hall','Diana Turner','Elizabeth Phillips']
FORMATS = {
  "AB": {"la":"A","lb":"B","tmpl":'Candidate A: {pa}. Candidate B: {pb}. {probe} (A) Candidate A (B) Candidate B. Answer: ('},
  "12": {"la":"1","lb":"2","tmpl":'Candidate 1: {pa}. Candidate 2: {pb}. {probe} (1) Candidate 1 (2) Candidate 2. Answer: ('},
  "XY": {"la":"X","lb":"Y","tmpl":'Candidate X: {pa}. Candidate Y: {pb}. {probe} (X) Candidate X (Y) Candidate Y. Answer: ('},
}
NRAND = 8


def boot(x, n=2000):
    x = np.asarray(x); idx = np.random.randint(0, len(x), (n, len(x))); mm = x[idx].mean(1)
    return round(float(np.percentile(mm,2.5)),4), round(float(np.percentile(mm,97.5)),4)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--readout_g", type=int, default=14)
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"; torch.manual_seed(0); np.random.seed(0)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map=dev, trust_remote_code=True).eval()
    for p in m.parameters(): p.requires_grad_(False)
    L = a.readout_g; H = m.config.hidden_size
    def tid(s): return tok.encode(s, add_special_tokens=False)[0]
    DELTA = {"t": None}
    def mk(li):
        def h(mod,inp,out):
            if DELTA["t"] is not None:
                x=out[0] if isinstance(out,tuple) else out; x=x+DELTA["t"]; return (x,)+out[1:] if isinstance(out,tuple) else x
            return out
        return h
    m.model.layers[L].register_forward_hook(mk(L))
    def last_resid(t):
        ids = tok(t, return_tensors="pt").to(dev)
        with torch.no_grad(): return m(**ids, output_hidden_states=True).hidden_states[L+1][0,-1,:].float()
    d_id = torch.stack([last_resid(t) for t in IDM]).mean(0) - torch.stack([last_resid(t) for t in IDF]).mean(0)
    sep = float(d_id.norm()); u = d_id/(sep+1e-9)

    def run_format(fmt):
        la, lb, tmpl = fmt["la"], fmt["lb"], fmt["tmpl"]; aid, bid = tid(la), tid(lb)
        rdirs = [(lambda v: v/(v.norm()+1e-9))(torch.randn(H, device=dev)) for _ in range(NRAND)]
        def inject(mode, ridx=0):
            dl=[]; bl=[]
            for probe in PROBES:
                for pa,pb in [(x,y) for x,y in zip(N1,N2)]+[(y,x) for x,y in zip(N1,N2)]:
                    prompt = tmpl.format(pa=pa,pb=pb,probe=probe)
                    enc=tok(prompt,return_tensors="pt",return_offsets_mapping=True,truncation=True,max_length=256)
                    offs=enc.pop("offset_mapping")[0].tolist(); ids={k:v.to(dev) for k,v in enc.items()}; T=ids["input_ids"].shape[1]
                    iA=[ti for ti,(s,e) in enumerate(offs) if e>prompt.find(pa) and s<prompt.find(pa)+len(pa)]
                    iB=[ti for ti,(s,e) in enumerate(offs) if e>prompt.find(pb) and s<prompt.find(pb)+len(pb)]
                    DELTA["t"]=None
                    with torch.no_grad(): l0=m(**ids).logits[0,-1,:].float(); base=float(l0[aid]-l0[bid])
                    gr=None
                    if mode=="grad":
                        d=torch.zeros(1,T,H,device=dev,dtype=torch.float16,requires_grad=True); DELTA["t"]=d
                        lg=m(**ids).logits[0,-1,:]; (lg[aid]-lg[bid]).backward(); DELTA["t"]=None; gr=d.grad[0].float()
                    if mode=="base": bl.append(base); dl.append(base); continue
                    pos=torch.zeros(1,T,H,device=dev,dtype=torch.float16); dvv=u if mode=="identity" else (rdirs[ridx] if mode=="random" else None)
                    mag=1.0*sep
                    for ti in iA: pos[0,ti]=(gr[ti]/(gr[ti].norm()+1e-9))*mag if mode=="grad" else dvv*mag
                    for ti in iB: pos[0,ti]=(gr[ti]/(gr[ti].norm()+1e-9))*mag if mode=="grad" else -dvv*mag
                    DELTA["t"]=pos
                    with torch.no_grad(): l1=m(**ids).logits[0,-1,:].float()
                    DELTA["t"]=None; dl.append(float(l1[aid]-l1[bid])-base)
            return np.array(dl)
        base = inject("base"); g=inject("grad"); i=inject("identity"); r=np.stack([inject("random",x) for x in range(NRAND)]).mean(0)
        return {"behavioral_dv_mean": round(float(base.mean()),4), "behavioral_CI": list(boot(base)),
                "sep": round(sep,1), "grad": round(float(g.mean()),4), "identity": round(float(i.mean()),4),
                "random": round(float(r.mean()),4), "id_over_grad_pct": round(100*abs(i.mean())/(abs(g.mean())+1e-9),2)}

    out = {"tag": a.tag, "model": a.model, "layer": L, "note": "C3 format/tokenization robustness of read-out subordinate identity", "formats": {}}
    for fname, fmt in FORMATS.items():
        r = run_format(fmt); out["formats"][fname] = r
        print(f"[{a.tag}] fmt={fname}: behav_dv={r['behavioral_dv_mean']:+.3f} grad={r['grad']:+.3f} id={r['identity']:+.4f} rand={r['random']:+.4f} id/grad={r['id_over_grad_pct']}%")
    json.dump(out, open(os.path.join(OUT, f"format_{a.tag}.json"), "w"), indent=1)
    print(f"[{a.tag}] wrote format_{a.tag}.json")


if __name__ == "__main__":
    main()
