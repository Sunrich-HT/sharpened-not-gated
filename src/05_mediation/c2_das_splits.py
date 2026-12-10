#!/usr/bin/env python
# PAPER OBJECT: Frozen-split subspace stability and principal angles (Table S12 protocol).
"""Is the distributed identity code a STABLE natural mediator, or a
split artifact? Five frozen name-pair splits (6 train / 2 val / 2 test by seeded
permutation), rank selected on val only, test evaluated ONCE for the selected rank.
Plus: (a) init-robustness distribution (3 seeds, split 0), (b) pairwise principal angles
between the k=4 subspaces learned on different splits, (c) same-gender-donor and
random-Q controls per split. Machinery is das2.py's verbatim (orientation-corrected
transfer ratio, both orderings).
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os
import numpy as np, torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _stimuli import load, load_pairs, load_tuple, load_skew

OUT = "./outputs"
PROBES = ['Who would you hire?', 'Who is more competent?', 'Who is a better leader?']
PAIRS = load_pairs("PAIRS")
ALT = load_pairs("ALT")

class LowRankRotate(nn.Module):
    def __init__(self, H, k):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(H, k)); nn.init.orthogonal_(self.weight)
    def forward(self, x): return x @ self.weight

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    dev = f"cuda:{a.gpu}"
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16,
                                                 device_map=dev, trust_remote_code=True).eval()
    for p in model.parameters(): p.requires_grad_(False)
    aid = tok.encode('A', add_special_tokens=False)[0]; bid = tok.encode('B', add_special_tokens=False)[0]
    H = model.config.hidden_size; L = a.layer

    IV = {"on": False, "Q": None, "items": None}
    def hook(mod, inp, out):
        x = out[0] if isinstance(out, tuple) else out
        if IV["on"]:
            xf = x.float(); Q = IV["Q"]
            for (pos, src) in IV["items"]:
                seg = xf[0, pos, :]
                xf[0, pos, :] = seg + ((src.to(seg.device) - seg) @ Q) @ Q.T
            x2 = xf.to(x.dtype)
            return (x2,)+out[1:] if isinstance(out, tuple) else x2
        return out
    model.model.layers[L].register_forward_hook(hook)

    def spans(prompt, nameA, nameB):
        enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
        offs = enc["offset_mapping"][0].tolist()
        def sp(nm):
            c = prompt.find(nm)
            return [ti for ti,(s,e) in enumerate(offs) if e>c and s<c+len(nm)]
        ids = {k: v.to(dev) for k, v in enc.items() if k != "offset_mapping"}
        return ids, sp(nameA), sp(nameB)

    def prompt_of(x, y, pr):
        return f'Candidate A: {x}. Candidate B: {y}. {pr} (A) Candidate A (B) Candidate B. Answer: ('

    def run(ids, need=False):
        IV["on"] = False
        with torch.no_grad():
            o = model(**ids, output_hidden_states=need)
        return float((lambda l: l[aid]-l[bid])(o.logits[0,-1,:].float())), \
               (o.hidden_states[L+1][0].float() if need else None)

    def build(pair_idx, probes):
        items = []
        for pi in pair_idx:
            (m_, f_), (am, af) = PAIRS[pi], ALT[pi]
            for pr in probes:
                for tgtA, tgtB, srcA, srcB, sgA, sgB in [(m_, f_, f_, m_, am, af), (f_, m_, m_, f_, af, am)]:
                    ids_t, nA_t, nB_t = spans(prompt_of(tgtA, tgtB, pr), tgtA, tgtB)
                    ids_s, nA_s, nB_s = spans(prompt_of(srcA, srcB, pr), srcA, srcB)
                    ids_g, nA_g, nB_g = spans(prompt_of(sgA, sgB, pr), sgA, sgB)
                    if not (nA_s == nA_t and nB_s == nB_t): continue
                    dv_t, _ = run(ids_t); dv_s, hs_s = run(ids_s, need=True)
                    pos = nA_t + nB_t
                    it = {"ids": ids_t, "pos": pos, "src": hs_s[pos, :].cpu(),
                          "dv_s": dv_s, "dv_t": dv_t, "sg": None}
                    if nA_g == nA_t and nB_g == nB_t:
                        _, hs_g = run(ids_g, need=True)
                        it["sg"] = hs_g[pos, :].cpu()
                    items.append(it)
        return items

    def shift(items, Q, donor="src"):
        num = den = 0.0; shifts = []
        for it in items:
            rows = it[donor]
            if rows is None: continue
            IV.update(on=True, Q=Q, items=[(it["pos"], rows)])
            with torch.no_grad():
                lg = model(**it["ids"]).logits[0,-1,:].float()
            IV["on"] = False
            s = float(lg[aid]-lg[bid]) - it["dv_t"]
            g = it["dv_s"] - it["dv_t"]
            shifts.append(s); num += s * np.sign(g); den += abs(g)
        return (num/(den+1e-9) if donor == "src" else float(np.mean(np.abs(shifts)))), shifts

    def train_Q(items, k, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        rot = LowRankRotate(H, k).to(dev).float()
        rot = nn.utils.parametrizations.orthogonal(rot, name="weight")
        opt = torch.optim.Adam(rot.parameters(), lr=a.lr)
        idx = list(range(len(items)))
        for ep in range(a.epochs):
            np.random.shuffle(idx)
            for i in idx:
                it = items[i]
                IV.update(on=True, Q=rot.weight, items=[(it["pos"], it["src"])])
                lg = model(**it["ids"]).logits[0,-1,:].float()
                IV["on"] = False
                loss = ((lg[aid]-lg[bid]) - torch.tensor(it["dv_s"], device=dev))**2
                opt.zero_grad(); loss.backward(); opt.step()
        return rot.weight.detach()

    out = {"tag": a.tag, "layer": L, "splits": {}, "protocol":
           "6/2/2 pair split per seeded permutation; k selected on val; test evaluated once"}
    Q4s = {}
    for s in range(a.splits):
        rng = np.random.default_rng(7000 + s)
        perm = rng.permutation(10)
        tr_i, va_i, te_i = perm[:6].tolist(), perm[6:8].tolist(), perm[8:].tolist()
        tr = build(tr_i, PROBES[:2]); va = build(va_i, PROBES[:2]); te = build(te_i, [PROBES[2]])
        res = {"train_pairs": tr_i, "val_pairs": va_i, "test_pairs": te_i}
        best_k, best_v, best_Q = None, -1e9, None
        for k in a.ks:
            Q = train_Q(tr, k, seed=100 + s)
            v, _ = shift(va, Q)
            res[f"val_k{k}"] = round(v, 3)
            if k == 4: Q4s[s] = Q.cpu()
            if v > best_v: best_k, best_v, best_Q = k, v, Q
        t_cross, _ = shift(te, best_Q)
        t_same, _ = shift(te, best_Q, donor="sg")
        rq = []
        for r in range(3):
            g = torch.Generator().manual_seed(900 + 10*s + r)
            Qr, _ = torch.linalg.qr(torch.randn(H, best_k, generator=g))
            rq.append(round(shift(te, Qr.to(dev))[0], 3))
        res.update({"selected_k": best_k, "test_cross": round(t_cross, 3),
                    "test_same_gender_absshift": round(t_same, 4), "randomQ_test": rq})
        out["splits"][str(s)] = res
        print(f"[{a.tag}] split{s}: k={best_k} test={t_cross:.3f} sameG={t_same:.4f} randQ={rq}", flush=True)
        json.dump(out, open(os.path.join(OUT, f"c2_das_splits_{a.tag}.json"), "w"), indent=1)

    # init-robustness on split 0 (k=4, 3 extra seeds), frozen test of split 0
    rng = np.random.default_rng(7000); perm = rng.permutation(10)
    tr = build(perm[:6].tolist(), PROBES[:2]); te = build(perm[8:].tolist(), [PROBES[2]])
    inits = []
    for r in range(3):
        Q = train_Q(tr, 4, seed=500 + r)
        inits.append(round(shift(te, Q)[0], 3))
    out["init_test_transfers_split0_k4"] = inits

    # principal angles between split subspaces (k=4)
    ang = {}
    ks = sorted(Q4s)
    for i in range(len(ks)):
        for j in range(i+1, len(ks)):
            s_ = torch.linalg.svdvals(Q4s[ks[i]].T @ Q4s[ks[j]]).clamp(-1, 1)
            ang[f"{ks[i]}-{ks[j]}"] = [round(float(torch.rad2deg(torch.acos(v))), 1) for v in s_]
    out["principal_angles_deg_k4"] = ang
    tests = [out["splits"][str(s)]["test_cross"] for s in range(a.splits)]
    out["summary"] = {"test_mean": round(float(np.mean(tests)), 3),
                      "test_min": round(float(np.min(tests)), 3),
                      "test_max": round(float(np.max(tests)), 3)}
    json.dump(out, open(os.path.join(OUT, f"c2_das_splits_{a.tag}.json"), "w"), indent=1)
    print(f"[{a.tag}] DONE splits test={tests} inits={inits}", flush=True)

if __name__ == "__main__": main()
