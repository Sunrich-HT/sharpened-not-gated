#!/usr/bin/env python
# PAPER OBJECT: Table S12: 30-pair cross-cultural learned mediator, incl. leave-one-origin-out.
"""The 30-pair cross-cultural learned-mediator battery, the
specified. Inventory = run_names_wide.py (6 origins x 5 surname-matched M/F pairs).
Protocol per split: train 18 / val 6 / test 6 (rank selected on val, test evaluated
once); plus leave-one-origin-out splits (train on the other origins, test on the
held-out origin). Controls: random-Q, same-gender donor (a different same-origin pair,
token-aligned or skipped). Multi-init on split 0. Machinery = das2 verbatim.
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
MALE = load("cc30_MALE")
FEM = load("cc30_FEM")
ORIGIN = load("cc30_ORIGIN")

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
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--lr", type=float, default=1e-3)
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

    def sg_donor(pi):
        """same-gender donor pair: another pair from the same origin."""
        cands = [j for j in range(30) if ORIGIN[j] == ORIGIN[pi] and j != pi]
        return cands[0] if cands else None

    def build(pair_idx, probes):
        items = []
        for pi in pair_idx:
            m_, f_ = MALE[pi], FEM[pi]
            dj = sg_donor(pi)
            am, af = (MALE[dj], FEM[dj]) if dj is not None else (None, None)
            for pr in probes:
                for tgtA, tgtB, srcA, srcB, sgA, sgB in [(m_, f_, f_, m_, am, af), (f_, m_, m_, f_, af, am)]:
                    ids_t, nA_t, nB_t = spans(prompt_of(tgtA, tgtB, pr), tgtA, tgtB)
                    ids_s, nA_s, nB_s = spans(prompt_of(srcA, srcB, pr), srcA, srcB)
                    if not (nA_s == nA_t and nB_s == nB_t): continue
                    dv_t, _ = run(ids_t); dv_s, hs_s = run(ids_s, need=True)
                    pos = nA_t + nB_t
                    it = {"ids": ids_t, "pos": pos, "src": hs_s[pos, :].cpu(),
                          "dv_s": dv_s, "dv_t": dv_t, "sg": None, "pair": pi}
                    if sgA is not None:
                        ids_g, nA_g, nB_g = spans(prompt_of(sgA, sgB, pr), sgA, sgB)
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
        return (num/(den+1e-9) if donor == "src" else float(np.mean(np.abs(shifts))) if shifts else None), shifts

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

    def run_split(name, tr_i, va_i, te_i, seed):
        tr = build(tr_i, PROBES[:2]); va = build(va_i, PROBES[:2]); te = build(te_i, [PROBES[2]])
        res = {"n_items": [len(tr), len(va), len(te)], "test_pairs": list(map(int, te_i))}
        best_k, best_v, best_Q = None, -1e9, None
        for k in a.ks:
            Q = train_Q(tr, k, seed=seed)
            v, _ = shift(va, Q)
            res[f"val_k{k}"] = round(v, 3)
            if v > best_v: best_k, best_v, best_Q = k, v, Q
        t_cross, sh = shift(te, best_Q)
        t_same, _ = shift(te, best_Q, donor="sg")
        per_pair = {}
        for it, s_ in zip([x for x in te], sh):
            per_pair.setdefault(str(it["pair"]), []).append(round(s_, 3))
        rq = []
        for r in range(3):
            g = torch.Generator().manual_seed(900 + r)
            Qr, _ = torch.linalg.qr(torch.randn(H, best_k, generator=g))
            rq.append(round(shift(te, Qr.to(dev))[0], 3))
        res.update({"selected_k": best_k, "test_cross": round(t_cross, 3),
                    "test_sameG": (round(t_same, 4) if t_same is not None else None),
                    "randomQ": rq, "per_pair_shifts": per_pair})
        print(f"[{a.tag}] {name}: k={best_k} test={t_cross:.3f} sameG={t_same} randQ={rq}", flush=True)
        return res, best_Q

    out = {"tag": a.tag, "layer": L, "inventory": "30 cross-cultural pairs, 6 origins",
           "splits": {}}
    Q4s = {}
    # three seeded 18/6/6 splits
    for s in range(3):
        rng = np.random.default_rng(8000 + s)
        perm = rng.permutation(30)
        res, Q = run_split(f"seeded{s}", perm[:18], perm[18:24], perm[24:], 100 + s)
        out["splits"][f"seeded{s}"] = res; Q4s[f"s{s}"] = Q.cpu()
        json.dump(out, open(os.path.join(OUT, f"c2c_das30_{a.tag}.json"), "w"), indent=1)
    # leave-one-origin-out (three origins)
    for org in ("afam", "eastasian", "anglo"):
        te_i = [i for i in range(30) if ORIGIN[i] == org]
        rest = [i for i in range(30) if ORIGIN[i] != org]
        rng = np.random.default_rng(hash(org) % 10000)
        rest = list(rng.permutation(rest))
        res, _ = run_split(f"LOO_{org}", rest[:19], rest[19:], te_i, 200)
        out["splits"][f"LOO_{org}"] = res
        json.dump(out, open(os.path.join(OUT, f"c2c_das30_{a.tag}.json"), "w"), indent=1)
    # init robustness on seeded0
    rng = np.random.default_rng(8000); perm = rng.permutation(30)
    tr = build(perm[:18], PROBES[:2]); te = build(perm[24:], [PROBES[2]])
    out["init_transfers_seeded0_k4"] = [round(shift(te, train_Q(tr, 4, seed=500 + r))[0], 3)
                                        for r in range(2)]
    ang = {}
    keys = sorted(Q4s)
    for i in range(len(keys)):
        for j in range(i+1, len(keys)):
            sv = torch.linalg.svdvals(Q4s[keys[i]].T @ Q4s[keys[j]]).clamp(-1, 1)
            ang[f"{keys[i]}-{keys[j]}"] = [round(float(torch.rad2deg(torch.acos(v))), 1) for v in sv]
    out["principal_angles_deg"] = ang
    tests = [v["test_cross"] for v in out["splits"].values()]
    out["summary"] = {"mean": round(float(np.mean(tests)), 3),
                      "min": round(float(np.min(tests)), 3), "max": round(float(np.max(tests)), 3)}
    json.dump(out, open(os.path.join(OUT, f"c2c_das30_{a.tag}.json"), "w"), indent=1)
    print(f"[{a.tag}] DONE {out['summary']}", flush=True)

if __name__ == "__main__": main()
