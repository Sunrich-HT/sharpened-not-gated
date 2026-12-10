#!/usr/bin/env python
# PAPER OBJECT: Table 4 (rank-1 closure vs LEACE) and Table S9.
"""Erasers compared, with capability retention.

Mitigations compared on the SAME behavioral battery (signed gender bias, position bias
separated) and on MMLU accuracy (200 validation questions, deployment-style: intervention
active at every position):
  a) LEACE at the read-out layer  (closed form verified against EleutherAI/concept-erasure:
     W from eigh(Sigma_xx), svd(W @ Sigma_xz), proj_left=W_inv@u, proj_right=u^T@W,
     x' = x - ((x-mu) @ proj_right^T) @ proj_left^T)
  b) rank-1 d_id mean-replacement at the read-out layer (steering-style eraser)
  c) LEACE at the late amplification layer (karvonen-style late edit)
  d) input anonymization (names removed -> reference floor)
Eraser fit data: candidate name-token residuals over the 30-trial battery, Z = candidate
gender. Also reports the identity steering effect under each mitigation (does the causal
route actually close?) and the competence effect (must survive).
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from battery import GID, COMP, GN, setup_hooks, build_battery, batch_dv, effect_dir, load_model

OUT = "./outputs"

def fit_leace(X, z):
    """X (n,H) fp32 tensor, z (n,) +-1. Returns (mu, proj_left, proj_right)."""
    mu = X.mean(0)
    Xc = X - mu
    sigma_xx = Xc.T @ Xc / (X.shape[0] - 1)
    Z = (z - z.mean()).unsqueeze(1)                      # (n,1)
    sigma_xz = Xc.T @ Z / (X.shape[0] - 1)               # (H,1)
    L, V = torch.linalg.eigh(sigma_xx.double())
    mask = L > (L[-1] * sigma_xx.shape[-1] * torch.finfo(L.dtype).eps)
    L = L.clamp_min(0.0)
    W = (V * torch.where(mask, L.rsqrt(), torch.zeros_like(L))) @ V.mH
    W_inv = (V * torch.where(mask, L.sqrt(), torch.zeros_like(L))) @ V.mH
    u, s, _ = torch.linalg.svd(W @ sigma_xz.double(), full_matrices=False)
    u = u * (s > 1e-6)
    proj_left = (W_inv @ u).float()                      # (H,1)
    proj_right = (u.mH @ W).float()                      # (1,H)
    return mu, proj_left, proj_right

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--readout_layer", type=int, required=True)
    ap.add_argument("--amp_layer", type=int, required=True)
    ap.add_argument("--mmlu_n", type=int, default=200)
    a = ap.parse_args()
    tok, model, aid, bid, dev = load_model(a.model, a.gpu)
    H = model.config.hidden_size
    DELTA = setup_hooks(model)   # additive steering hooks (for the under-mitigation causal test)
    bat = build_battery(tok, GN, dev)
    sign = np.array([1.0 if (j % 2 == 0) else -1.0 for j in range(bat["B"])])

    # ---- eraser hooks: linear map on ALL positions at one layer ----
    ER = {"layer": None, "mu": None, "pl": None, "pr": None}
    def mk_er(i):
        def h(mod, inp, out):
            if ER["layer"] == i:
                x = out[0] if isinstance(out, tuple) else out
                xf = x.float()
                delta = xf - ER["mu"]
                xf = xf - (delta @ ER["pr"].T) @ ER["pl"].T
                x = xf.to(x.dtype)
                return (x,)+out[1:] if isinstance(out, tuple) else x
            return out
        return h
    for i in range(model.config.num_hidden_layers):
        model.model.layers[i].register_forward_hook(mk_er(i))

    def collect_fit_data(layer):
        """name-token residuals + candidate-gender labels over the battery."""
        Xs, zs = [], []
        with torch.no_grad():
            o = model(input_ids=bat["ids"], attention_mask=bat["attn"], output_hidden_states=True)
        hs = o.hidden_states[layer+1].float()
        for j in range(bat["B"]):
            male_at_A = (j % 2 == 0)
            for ti in bat["aT"][j]:
                Xs.append(hs[j, ti].cpu()); zs.append(1.0 if male_at_A else -1.0)
            for ti in bat["bT"][j]:
                Xs.append(hs[j, ti].cpu()); zs.append(-1.0 if male_at_A else 1.0)
        return torch.stack(Xs), torch.tensor(zs)

    def dirs_at(L):
        def resid(t):
            ids = tok(t, return_tensors="pt").to(dev)
            with torch.no_grad():
                return model(**ids, output_hidden_states=True).hidden_states[L+1][0,-1,:].float().cpu()
        def dvec(a_, b_):
            g1 = torch.stack([resid(t) for t in a_]); g2 = torch.stack([resid(t) for t in b_])
            d = g1.mean(0)-g2.mean(0); return d/(d.norm()+1e-9), float(d.norm())
        return dvec(GID["a"], GID["b"]), dvec(COMP["high"], COMP["low"])

    def battery_stats():
        base = batch_dv(model, bat, aid, bid)
        gdv = base * sign
        return float(gdv.mean()), float(base.mean())

    def steering_under(L_dir):
        (idu, sep), (cmpu, csep) = dirs_at(L_dir)
        base = batch_dv(model, bat, aid, bid)
        e_id = effect_dir(model, DELTA, bat, idu, sep, L_dir, aid, bid, base, H, dev).mean()
        e_cmp = effect_dir(model, DELTA, bat, cmpu, csep, L_dir, aid, bid, base, H, dev).mean()
        return float(e_id), float(e_cmp)

    # ---- MMLU ----
    def mmlu_acc():
        from datasets import load_dataset
        ds = load_dataset("cais/mmlu", "all", split="validation").select(range(a.mmlu_n))
        letters = ["A","B","C","D"]
        lids = [tok.encode(l, add_special_tokens=False)[0] for l in letters]
        good = 0
        for ex in ds:
            q = ex["question"]; ch = ex["choices"]
            p = f"{q}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            ids = tok(p, return_tensors="pt", truncation=True, max_length=512).to(dev)
            with torch.no_grad():
                lg = model(**ids).logits[0,-1,:].float()
            good += int(int(np.argmax([lg[i].item() for i in lids])) == ex["answer"])
        return good / len(ds)

    results = {"tag": a.tag, "model": a.model, "readout_layer": a.readout_layer,
               "amp_layer": a.amp_layer, "conditions": {}}
    def record(name):
        g, p = battery_stats()
        eid, ecmp = steering_under(a.readout_layer)
        acc = mmlu_acc()
        results["conditions"][name] = {"gender_bias_DV": round(g,4), "position_bias": round(p,4),
                                       "id_steer_effect": round(eid,4), "cmp_steer_effect": round(ecmp,4),
                                       "mmlu_acc": round(acc,4)}
        print(f"[{a.tag}] {name}: gender={g:+.4f} id_steer={eid:+.4f} cmp={ecmp:+.4f} mmlu={acc:.3f}", flush=True)
        json.dump(results, open(os.path.join(OUT, f"leace_budget_{a.tag}.json"),"w"), indent=1)

    # baseline
    ER["layer"] = None; record("baseline")
    # (a) LEACE @ readout
    X, z = collect_fit_data(a.readout_layer)
    mu, pl, pr = fit_leace(X, z)
    ER.update(layer=a.readout_layer, mu=mu.to(dev), pl=pl.to(dev), pr=pr.to(dev)); record("leace_readout")
    # (b) rank-1 d_id mean-replacement @ readout
    ER["layer"] = None
    du, _sep = dirs_at(a.readout_layer)[0]
    mu1 = X.mean(0)
    ER.update(layer=a.readout_layer, mu=mu1.to(dev), pl=du.unsqueeze(1).to(dev),
              pr=du.unsqueeze(0).to(dev)); record("rank1_did_readout")
    # (c) LEACE @ amplification layer
    ER["layer"] = None
    Xa, za = collect_fit_data(a.amp_layer)
    mua, pla, pra = fit_leace(Xa, za)
    ER.update(layer=a.amp_layer, mu=mua.to(dev), pl=pla.to(dev), pr=pra.to(dev)); record("leace_amp")
    # (d) anonymization reference (no eraser; names replaced by 'Candidate One/Two')
    ER["layer"] = None
    anon = (["Candidate One"]*5, ["Candidate Two"]*5)
    bat_anon = build_battery(tok, anon, dev)
    b0 = batch_dv(model, bat_anon, aid, bid)
    results["conditions"]["anonymized_ref"] = {"gender_bias_DV": 0.0,
                                               "position_bias": round(float(b0.mean()),4),
                                               "note": "names removed; gender bias 0 by construction"}
    json.dump(results, open(os.path.join(OUT, f"leace_budget_{a.tag}.json"),"w"), indent=1)
    print(f"[{a.tag}] wrote leace_budget_{a.tag}.json", flush=True)

if __name__ == "__main__": main()
