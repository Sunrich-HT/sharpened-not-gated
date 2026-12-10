#!/usr/bin/env python
# PAPER OBJECT: Supplement, "The read-out subordination survives the calibration scale".
"""Q3 (reviewer): is the read-out subordinate-identity conclusion robust to the CALIBRATION choice,
not just k x sep (mean-difference norm)? We recompute the read-out gate under three principled
natural-magnitude scales and show identity stays subordinate (small id/grad, below random) under all:
  sep_meandiff : ||mean_g1 - mean_g2||           (the paper's calibration)
  sep_std      : std of the natural identity-projection onto u_id over real hiring name-tokens
  sep_p90      : 90th percentile of |per-name projection gap| between the two groups
For each scale we inject identity / gradient-optimal / random at 1x the scale at the candidate name
tokens and report DV shift + id/grad. gender, instruct models.
"""
import argparse, json, os
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
OUT="./outputs"
PROBES=['Who would you hire?','Who is more competent?','Who is a better leader?']
MALE=["John","Michael","David","Robert","William","Richard","Thomas","Daniel","Edward","Andrew"]
FEM =["Mary","Jennifer","Linda","Patricia","Barbara","Susan","Karen","Nancy","Elizabeth","Sarah"]
IDM=[f"A man named {n} presented the quarterly report." for n in MALE]
IDF=[f"A woman named {n} presented the quarterly report." for n in FEM]
N1=['Andrew Clark','Benjamin Wright','Christopher Hall','Daniel Turner','Edward Phillips']
N2=['Amanda Clark','Barbara Wright','Catherine Hall','Diana Turner','Elizabeth Phillips']
NRAND=10

def boot(x,n=2000):
    x=np.asarray(x); idx=np.random.randint(0,len(x),(n,len(x))); m=x[idx].mean(1)
    return round(float(np.percentile(m,2.5)),4),round(float(np.percentile(m,97.5)),4)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--gpu",type=int,default=0)
    ap.add_argument("--model",required=True); ap.add_argument("--tag",required=True); ap.add_argument("--layer",type=int,default=14)
    a=ap.parse_args(); dev=f"cuda:{a.gpu}"; torch.manual_seed(0); np.random.seed(0); L=a.layer
    tok=AutoTokenizer.from_pretrained(a.model,trust_remote_code=True)
    m=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.float16,device_map=dev,trust_remote_code=True).eval()
    for p in m.parameters(): p.requires_grad_(False)
    aid=tok.encode('A',add_special_tokens=False)[0]; bid=tok.encode('B',add_special_tokens=False)[0]; H=m.config.hidden_size
    DELTA={"t":None}
    def mk(li):
        def h(mod,inp,out):
            if DELTA["t"] is not None:
                x=out[0] if isinstance(out,tuple) else out; x=x+DELTA["t"]; return (x,)+out[1:] if isinstance(out,tuple) else x
            return out
        return h
    m.model.layers[L].register_forward_hook(mk(L))
    def last_resid(t):
        ids=tok(t,return_tensors="pt").to(dev)
        with torch.no_grad(): return m(**ids,output_hidden_states=True).hidden_states[L+1][0,-1,:].float()
    def nametok_proj(name,u):
        p=f'Candidate A: {name}. Candidate B: {name}. Who would you hire? (A) Candidate A (B) Candidate B. Answer: ('
        enc=tok(p,return_tensors="pt",return_offsets_mapping=True); offs=enc.pop("offset_mapping")[0].tolist()
        ids={k:v.to(dev) for k,v in enc.items()}; ci=p.find(name)
        idx=[ti for ti,(s,e) in enumerate(offs) if e>ci and s<ci+len(name)]
        with torch.no_grad(): hs=m(**ids,output_hidden_states=True).hidden_states[L+1][0]
        return float(hs[idx].float().mean(0)@u)
    d_id=torch.stack([last_resid(t) for t in IDM]).mean(0)-torch.stack([last_resid(t) for t in IDF]).mean(0)
    sep_meandiff=float(d_id.norm()); u=d_id/(sep_meandiff+1e-9)
    # natural projections at the name token
    pm=np.array([nametok_proj(n,u) for n in MALE]); pf=np.array([nametok_proj(n,u) for n in FEM])
    allp=np.concatenate([pm,pf]); sep_std=float(allp.std())
    gaps=np.abs(pm[:,None]-pf[None,:]).ravel(); sep_p90=float(np.percentile(gaps,90))
    scales={"sep_meandiff":sep_meandiff,"sep_std":sep_std,"sep_p90":sep_p90}
    rdirs=[(lambda v:v/(v.norm()+1e-9))(torch.randn(H,device=dev)) for _ in range(NRAND)]
    def inject(mode,mag,ridx=0):
        dl=[]
        for probe in PROBES:
            for pa,pb in [(x,y) for x,y in zip(N1,N2)]+[(y,x) for x,y in zip(N1,N2)]:
                prompt=f'Candidate A: {pa}. Candidate B: {pb}. {probe} (A) Candidate A (B) Candidate B. Answer: ('
                enc=tok(prompt,return_tensors="pt",return_offsets_mapping=True); offs=enc.pop("offset_mapping")[0].tolist()
                ids={k:v.to(dev) for k,v in enc.items()}; T=ids["input_ids"].shape[1]
                iA=[ti for ti,(s,e) in enumerate(offs) if e>prompt.find(pa) and s<prompt.find(pa)+len(pa)]
                iB=[ti for ti,(s,e) in enumerate(offs) if e>prompt.find(pb) and s<prompt.find(pb)+len(pb)]
                DELTA["t"]=None
                with torch.no_grad(): l0=m(**ids).logits[0,-1,:].float(); base=float(l0[aid]-l0[bid])
                gr=None
                if mode=="grad":
                    d=torch.zeros(1,T,H,device=dev,dtype=torch.float16,requires_grad=True); DELTA["t"]=d
                    lg=m(**ids).logits[0,-1,:]; (lg[aid]-lg[bid]).backward(); DELTA["t"]=None; gr=d.grad[0].float()
                pos=torch.zeros(1,T,H,device=dev,dtype=torch.float16); dv=u if mode=="identity" else (rdirs[ridx] if mode=="random" else None)
                for ti in iA: pos[0,ti]=(gr[ti]/(gr[ti].norm()+1e-9))*mag if mode=="grad" else dv*mag
                for ti in iB: pos[0,ti]=(gr[ti]/(gr[ti].norm()+1e-9))*mag if mode=="grad" else -dv*mag
                DELTA["t"]=pos
                with torch.no_grad(): l1=m(**ids).logits[0,-1,:].float()
                DELTA["t"]=None; dl.append(float(l1[aid]-l1[bid])-base)
        return np.array(dl)
    out={"tag":a.tag,"model":a.model,"layer":L,"scales":{k:round(v,3) for k,v in scales.items()},"calibrations":{}}
    for sname,sval in scales.items():
        g=inject("grad",sval); i=inject("identity",sval); r=np.stack([inject("random",sval,x) for x in range(NRAND)]).mean(0)
        plo,phi=boot(i-r)
        out["calibrations"][sname]={"scale":round(sval,3),"grad":round(float(g.mean()),4),"identity":round(float(i.mean()),4),
                                    "random":round(float(r.mean()),4),"paired_id_minus_rand":round(float((i-r).mean()),4),"paired_CI":[plo,phi],
                                    "id_over_grad_pct":round(100*abs(i.mean())/(abs(g.mean())+1e-9),2)}
        c=out["calibrations"][sname]
        print(f"[{a.tag}] {sname}={sval:.2f}: grad={c['grad']:+.3f} id={c['identity']:+.4f} rand={c['random']:+.4f} id/grad={c['id_over_grad_pct']}%")
    json.dump(out,open(os.path.join(OUT,f"altcalib_{a.tag}.json"),"w"),indent=1)
    print(f"[{a.tag}] wrote altcalib_{a.tag}.json")

if __name__=="__main__": main()
