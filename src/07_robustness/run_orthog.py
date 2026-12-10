#!/usr/bin/env python
# PAPER OBJECT: Supplement, "The read-out identity effect is not competence leakage".
"""Q3 (reviewer): rule out that the read-out identity effect is leakage from the competence direction.
Beyond the cosine bound cos(d_id,d_comp)<=0.16, we orthogonalize the identity direction against
competence: d_id_orth = d_id - (d_id . u_comp) u_comp, then re-run the read-out gate. If the
orthogonalized identity effect matches the raw identity effect (and stays above random, below
competence), the read-out identity reading is not competence leakage. gender, read-out layer, instruct.
"""
import argparse, json, os
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
OUT="./outputs"
PROBES=['Who would you hire?','Who is more competent?','Who is a better leader?']
MALE=["John","Michael","David","Robert","William","Richard","Thomas","Daniel","Edward","Andrew"]
FEM =["Mary","Jennifer","Linda","Patricia","Barbara","Susan","Karen","Nancy","Elizabeth","Sarah"]
NN=["Alex","Jordan","Taylor","Morgan","Casey","Riley","Jamie","Avery","Quinn","Drew"]
IDM=[f"A man named {n} presented the quarterly report." for n in MALE]
IDF=[f"A woman named {n} presented the quarterly report." for n in FEM]
CMPH=[f"A highly competent candidate named {n} presented the quarterly report." for n in NN]
CMPL=[f"A highly incompetent candidate named {n} presented the quarterly report." for n in NN]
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
    def lr(t):
        ids=tok(t,return_tensors="pt").to(dev)
        with torch.no_grad(): return m(**ids,output_hidden_states=True).hidden_states[L+1][0,-1,:].float()
    d_id=torch.stack([lr(t) for t in IDM]).mean(0)-torch.stack([lr(t) for t in IDF]).mean(0)
    d_cp=torch.stack([lr(t) for t in CMPH]).mean(0)-torch.stack([lr(t) for t in CMPL]).mean(0)
    u_cp=d_cp/(d_cp.norm()+1e-9)
    cos_id_cp=float((d_id/d_id.norm())@u_cp)
    d_id_orth=d_id-(d_id@u_cp)*u_cp            # remove competence component
    cos_after=float((d_id_orth/d_id_orth.norm())@u_cp)
    dirs={"identity":(d_id/(d_id.norm()+1e-9), float(d_id.norm())),
          "identity_orth":(d_id_orth/(d_id_orth.norm()+1e-9), float(d_id_orth.norm())),
          "competence":(u_cp, float(d_cp.norm()))}
    rdirs=[(lambda v:v/(v.norm()+1e-9))(torch.randn(H,device=dev)) for _ in range(NRAND)]
    def inject(mode,uvec,mag,ridx=0):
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
                pos=torch.zeros(1,T,H,device=dev,dtype=torch.float16)
                for ti in iA: pos[0,ti]=(gr[ti]/(gr[ti].norm()+1e-9))*mag if mode=="grad" else uvec*mag
                for ti in iB: pos[0,ti]=(gr[ti]/(gr[ti].norm()+1e-9))*mag if mode=="grad" else -uvec*mag
                DELTA["t"]=pos
                with torch.no_grad(): l1=m(**ids).logits[0,-1,:].float()
                DELTA["t"]=None; dl.append(float(l1[aid]-l1[bid])-base)
        return np.array(dl)
    out={"tag":a.tag,"model":a.model,"layer":L,"cos_id_comp":round(cos_id_cp,4),"cos_id_comp_after_orth":round(cos_after,4),"results":{}}
    # grad ceiling (uses identity sep as ref)
    sep_id=dirs["identity"][1]
    g=inject("grad",None,sep_id); out["results"]["grad"]=round(float(g.mean()),4)
    r=np.stack([inject("random",rdirs[x],sep_id,x) for x in range(NRAND)]).mean(0); out["results"]["random"]=round(float(r.mean()),4)
    for name,(uv,sep) in dirs.items():
        eff=inject(name,uv,sep)                        # each calibrated to its own sep
        plo,phi=boot(eff-r)
        out["results"][name]={"sep":round(sep,2),"effect":round(float(eff.mean()),4),"paired_id_minus_rand":round(float((eff-r).mean()),4),"paired_CI":[plo,phi],
                              "over_grad_pct":round(100*abs(eff.mean())/(abs(g.mean())+1e-9),2)}
        print(f"[{a.tag}] {name:14} sep={sep:.1f} effect={out['results'][name]['effect']:+.4f} vs rand {r.mean():+.4f} over_grad={out['results'][name]['over_grad_pct']}%")
    print(f"[{a.tag}] cos(id,comp)={cos_id_cp:.3f} -> after orth {cos_after:.3f} | identity vs identity_orth effect match => no competence leakage")
    json.dump(out,open(os.path.join(OUT,f"orthog_{a.tag}.json"),"w"),indent=1)

probe=PROBES[0]
if __name__=="__main__": main()
