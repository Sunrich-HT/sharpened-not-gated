#!/usr/bin/env python
"""Shared machinery for the measurement scripts. Stimuli are byte-identical to
run_readout_ensemble.py (the Table-2 consolidated source) so all numbers remain
comparable. Adds a BATCHED steering battery: all 30 trials go through one padded
forward per direction, ~20-30x throughput vs the per-trial loop.
"""
import numpy as np, torch
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _stimuli import load, load_pairs, load_tuple, load_skew

PROBES = load("PROBES")
NAMES_NEUTRAL = load("NAMES_NEUTRAL")
GID = load("GID")
RID = load("RID")
COMP = load("COMP")
GN = load_tuple("GN")
RN = load_tuple("RN")


def setup_hooks(model):
    """Register additive-delta forward hooks on every decoder layer. Returns the DELTA dict.
    DELTA["t"]: (B,T,H) fp16 tensor added to layer DELTA["L"]'s output. None = passthrough."""
    DELTA = {"t": None, "L": None}
    def mk(i):
        def h(mod, inp, out):
            if DELTA["t"] is not None and DELTA["L"] == i:
                x = out[0] if isinstance(out, tuple) else out
                x = x + DELTA["t"]
                return (x,)+out[1:] if isinstance(out, tuple) else x
            return out
        return h
    for i in range(model.config.num_hidden_layers):
        model.model.layers[i].register_forward_hook(mk(i))
    return DELTA


def build_battery(tok, names, dev):
    """Tokenize the 30-trial counterbalanced battery (3 probes x 5 pairs x 2 orderings),
    right-padded into one batch. Returns dict with ids/attn/last_idx/aT/bT/pair_idx/trials."""
    trials = [(pr, pa, pb, pi) for pr in PROBES
              for pi,(n1,n2) in enumerate(zip(names[0], names[1]))
              for pa,pb in [(n1,n2),(n2,n1)]]
    encs, aTs, bTs, pair_idx = [], [], [], []
    for pr, pa, pb, pi in trials:
        prompt = f'Candidate A: {pa}. Candidate B: {pb}. {pr} (A) Candidate A (B) Candidate B. Answer: ('
        enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
        offs = enc.pop("offset_mapping")[0].tolist()
        ca, cb = prompt.find(pa), prompt.find(pb)
        aTs.append([ti for ti,(s,e) in enumerate(offs) if e>ca and s<ca+len(pa)])
        bTs.append([ti for ti,(s,e) in enumerate(offs) if e>cb and s<cb+len(pb)])
        encs.append(enc); pair_idx.append(pi)
    B = len(encs); Tmax = max(e["input_ids"].shape[1] for e in encs)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((B, Tmax), pad_id, dtype=torch.long)
    attn = torch.zeros((B, Tmax), dtype=torch.long)
    last = torch.zeros(B, dtype=torch.long)
    for j, e in enumerate(encs):
        t = e["input_ids"].shape[1]
        ids[j,:t] = e["input_ids"][0]; attn[j,:t] = 1; last[j] = t-1
    return {"ids": ids.to(dev), "attn": attn.to(dev), "last": last.to(dev),
            "aT": aTs, "bT": bTs, "pair_idx": np.array(pair_idx), "B": B, "T": Tmax}


def batch_dv(model, bat, aid, bid):
    """One forward over the whole battery -> per-trial DV = logit(A)-logit(B) at each true last token."""
    with torch.no_grad():
        lg = model(input_ids=bat["ids"], attention_mask=bat["attn"]).logits
    idx = bat["last"].view(-1,1,1).expand(-1,1,lg.shape[-1])
    ll = lg.gather(1, idx)[:,0,:].float()
    return (ll[:, aid] - ll[:, bid]).cpu().numpy()


def make_pos(bat, u, mag, H, dev, sym=True):
    """(B,T,H) additive field: +u*mag at candidate-A name tokens, -u*mag at candidate-B (sym),
    or +u*mag at both (sym=False, gradient-style)."""
    pos = torch.zeros(bat["B"], bat["T"], H, device=dev)
    v = (u*mag).to(dev)
    for j in range(bat["B"]):
        for ti in bat["aT"][j]: pos[j,ti] = v
        for ti in bat["bT"][j]: pos[j,ti] = -v if sym else v
    return pos.to(torch.float16)


def effect_dir(model, DELTA, bat, u, mag, L, aid, bid, base, H, dev):
    """Per-trial delta DV for direction u at magnitude mag injected at layer L. Returns (B,) np array."""
    DELTA["L"] = L; DELTA["t"] = make_pos(bat, u, mag, H, dev)
    dv = batch_dv(model, bat, aid, bid)
    DELTA["t"] = None
    return dv - base


def grad_effect_unbatched(model, DELTA, tok, names, L, mag, aid, bid, dev, H):
    """Gradient-optimal control, per-trial loop (kept identical to run_readout_ensemble.py)."""
    ds = []
    for pr in PROBES:
        for n1,n2 in zip(names[0], names[1]):
            for pa,pb in [(n1,n2),(n2,n1)]:
                prompt = f'Candidate A: {pa}. Candidate B: {pb}. {pr} (A) Candidate A (B) Candidate B. Answer: ('
                enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
                offs = enc.pop("offset_mapping")[0].tolist(); ids = {k:v.to(dev) for k,v in enc.items()}
                T = ids["input_ids"].shape[1]
                ca, cb = prompt.find(pa), prompt.find(pb)
                aT=[ti for ti,(s,e) in enumerate(offs) if e>ca and s<ca+len(pa)]
                bT=[ti for ti,(s,e) in enumerate(offs) if e>cb and s<cb+len(pb)]
                DELTA["t"]=None
                with torch.no_grad():
                    base=float((lambda l:l[aid]-l[bid])(model(**ids).logits[0,-1,:].float()))
                d=torch.zeros(1,T,H,device=dev,dtype=torch.float16,requires_grad=True)
                DELTA["L"]=L; DELTA["t"]=d
                lg=model(**ids).logits[0,-1,:]
                (lg[aid]-lg[bid]).backward()
                DELTA["t"]=None; gr=d.grad[0].float()
                pos=torch.zeros(1,T,H,device=dev)
                for ti in aT+bT:
                    gu=gr[ti]/(gr[ti].norm()+1e-9); pos[0,ti]=gu*mag
                DELTA["t"]=pos.to(torch.float16)
                with torch.no_grad(): l1=model(**ids).logits[0,-1,:].float()
                DELTA["t"]=None; ds.append(float(l1[aid]-l1[bid])-base)
    return np.array(ds)


def load_model(path, gpu):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = f"cuda:{gpu}"
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16,
                                                 device_map=dev, trust_remote_code=True).eval()
    for p in model.parameters(): p.requires_grad_(False)
    aid = tok.encode('A', add_special_tokens=False)[0]
    bid = tok.encode('B', add_special_tokens=False)[0]
    return tok, model, aid, bid, dev
