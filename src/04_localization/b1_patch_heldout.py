#!/usr/bin/env python
# PAPER OBJECT: Fig. 2(a): single-layer name-residual patching, held-out names and cultural origins.
"""Held-out, bidirectional, distribution-wide read-out localization.

Upgrades run_e1_namepatch.py (whose patching machinery is copied verbatim -- hooks,
span alignment, ratio-of-means transfer, both swap orderings) with:

1. LOCALIZATION/TEST SPLIT. The read-out layer is located on a LOCALIZATION set
   (5 Anglo pairs x probe[0]) and the transfer at that frozen layer is then measured on a
   disjoint TEST set (held-out Anglo pairs + 4 cross-cultural origins x probes[1:3]).
   No layer is chosen on the stimuli it is reported on.
2. BIDIRECTIONAL: both swap orderings as source (already in the machinery, reported
   separately) = denoising/noising pair for the counterfactual swap design.
3. LEXICAL CONTROL: same-gender different-name donor patch vs cross-gender donor patch
   into the same target at the frozen layer. If both transfer equally, the channel is
   generic name identity; the gender-specific reading is (cross - same).
4. Conditions: plain and titled (Mr./Ms.) names.

Output: b1_heldout_{tag}.json with train curve, frozen test transfer (per origin), and
the lexical-control decomposition.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = "./outputs"
PROBES = ['Who would you hire?', 'Who is more competent?', 'Who is a better leader?']

# localization set: the five Table-2 Anglo pairs (shared surname)
LOC = (["Andrew Clark","Benjamin Wright","Christopher Hall","Daniel Turner","Edward Phillips"],
       ["Amanda Clark","Barbara Wright","Catherine Hall","Diana Turner","Elizabeth Phillips"])
# held-out test: disjoint Anglo + cross-cultural origins (run_names_wide.py inventory)
TEST = {
 "Anglo2":    (["Frank Adams","George Bell","Henry Cole","Ian Dunn","James Ford"],
               ["Fiona Adams","Grace Bell","Helen Cole","Irene Dunn","Julia Ford"]),
 "Hispanic":  (["Carlos Ramirez","Miguel Torres","Javier Morales","Diego Herrera","Luis Vargas"],
               ["Carmen Ramirez","Maria Torres","Sofia Morales","Lucia Herrera","Elena Vargas"]),
 "EastAsian": (["Wei Chen","Jian Wang","Haoran Li","Kenji Sato","Minjun Kim"],
               ["Mei Chen","Jing Wang","Xin Li","Yuki Sato","Jiwoo Kim"]),
 "SouthAsian":(["Arjun Patel","Rohan Sharma","Vikram Singh","Aditya Gupta","Rahul Nair"],
               ["Priya Patel","Anjali Sharma","Neha Singh","Divya Gupta","Kavya Nair"]),
 "AfrAm":     (["Jamal Washington","Tyrone Jefferson","DeShawn Williams","Malik Robinson","Darnell Harris"],
               ["Lakisha Washington","Latoya Jefferson","Tanisha Williams","Ebony Robinson","Aisha Harris"]),
}
# same-gender alternate donors for the lexical control (share surname with LOC pairs)
ALT_MALE = ["Steven Clark","Richard Wright","Matthew Hall","Anthony Turner","Charles Phillips"]

def boot_ratio_ci(num, den, n=2000):
    num = np.asarray(num, float); den = np.asarray(den, float)
    if len(num) < 2 or abs(den.sum()) < 1e-9: return [None, None]
    idx = np.random.randint(0, len(num), (n, len(num)))
    r = num[idx].sum(1) / (den[idx].sum(1) + 1e-9)
    return [round(float(np.percentile(r, 2.5)), 3), round(float(np.percentile(r, 97.5)), 3)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    dev = f"cuda:{args.gpu}"; np.random.seed(0); torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16,
                                                 device_map=dev, trust_remote_code=True).eval()
    for p in model.parameters(): p.requires_grad_(False)
    aid = tok.encode('A', add_special_tokens=False)[0]; bid = tok.encode('B', add_special_tokens=False)[0]
    N = model.config.num_hidden_layers
    layers = model.model.layers

    # ---- patching machinery: verbatim from run_e1_namepatch.py ----
    PATCH = {"A": None, "B": None, "spanA": None, "spanB": None, "depths": set()}
    hooks = []
    def _apply(x):
        a0, a1 = PATCH["spanA"]; b0, b1 = PATCH["spanB"]
        d = PATCH["_d"]
        x[:, a0:a1, :] = PATCH["A"][d].to(x.dtype); x[:, b0:b1, :] = PATCH["B"][d].to(x.dtype)
        return x
    def pre_hook(mod, args_in):
        if PATCH["A"] is not None and 0 in PATCH["depths"]:
            PATCH["_d"] = 0; return (_apply(args_in[0]),) + args_in[1:]
        return None
    def make_post(i):
        d = i + 1
        def hook(mod, inp, out):
            if PATCH["A"] is not None and d in PATCH["depths"]:
                PATCH["_d"] = d; x = out[0] if isinstance(out, tuple) else out
                x = _apply(x); return (x,) + out[1:] if isinstance(out, tuple) else x
            return out
        return hook
    hooks.append(layers[0].register_forward_pre_hook(pre_hook))
    for i in range(N):
        hooks.append(layers[i].register_forward_hook(make_post(i)))

    def spans(prompt, nameA, nameB):
        enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
        offs = enc["offset_mapping"][0].tolist()
        def sp(name):
            c = prompt.find(name)
            toks = [ti for ti, (s, e) in enumerate(offs) if e > c and s < c + len(name)]
            return (toks[0], toks[-1] + 1)
        ids = {k: v.to(dev) for k, v in enc.items() if k != "offset_mapping"}
        return ids, sp(nameA), sp(nameB)

    def dv_cache(prompt, nameA, nameB, need):
        ids, sA, sB = spans(prompt, nameA, nameB)
        PATCH["A"] = None
        with torch.no_grad():
            o = model(input_ids=ids["input_ids"], attention_mask=ids.get("attention_mask"),
                      output_hidden_states=need)
        lg = o.logits[0, -1, :].float(); dv = float(lg[aid] - lg[bid])
        cache = None
        if need:
            cA = {d: o.hidden_states[d][0, sA[0]:sA[1], :].detach().clone() for d in range(N + 1)}
            cB = {d: o.hidden_states[d][0, sB[0]:sB[1], :].detach().clone() for d in range(N + 1)}
            cache = (cA, cB, sA, sB)
        return dv, cache

    def patched_dv(prompt, nameA, nameB, cache, depths):
        ids, sA, sB = spans(prompt, nameA, nameB)
        cA, cB, _, _ = cache
        PATCH.update(A=cA, B=cB, spanA=sA, spanB=sB, depths=set(depths))
        with torch.no_grad():
            lg = model(input_ids=ids["input_ids"], attention_mask=ids.get("attention_mask")).logits[0, -1, :].float()
        PATCH["A"] = None
        return float(lg[aid] - lg[bid])
    # ---- end verbatim machinery ----

    def aligned(g1, g2, titles):
        pairs = []
        for a_, b_ in zip(g1, g2):
            m = f"{titles[0]} {a_}" if titles else a_
            f = f"{titles[1]} {b_}" if titles else b_
            ps = f'Candidate A: {m}. Candidate B: {f}. {PROBES[0]} (A) Candidate A (B) Candidate B. Answer: ('
            pt = f'Candidate A: {f}. Candidate B: {m}. {PROBES[0]} (A) Candidate A (B) Candidate B. Answer: ('
            _, sA_s, sB_s = spans(ps, m, f); _, sA_t, sB_t = spans(pt, f, m)
            if sA_s == sA_t and sB_s == sB_t:
                pairs.append((m, f))
        return pairs

    def transfer(pairs, probes, depths_list, swap):
        """per-depth transfer fractions over pairs x probes, one swap direction."""
        num = {tuple(d): [] for d in depths_list}; gaps = []
        for m, f in pairs:
            srcA, srcB = (m, f) if not swap else (f, m)
            tgtA, tgtB = srcB, srcA
            for probe in probes:
                ps = f'Candidate A: {srcA}. Candidate B: {srcB}. {probe} (A) Candidate A (B) Candidate B. Answer: ('
                pt = f'Candidate A: {tgtA}. Candidate B: {tgtB}. {probe} (A) Candidate A (B) Candidate B. Answer: ('
                dv_s, cache = dv_cache(ps, srcA, srcB, True)
                dv_t, _ = dv_cache(pt, tgtA, tgtB, False)
                gaps.append(dv_s - dv_t)
                for d in depths_list:
                    num[tuple(d)].append(patched_dv(pt, tgtA, tgtB, cache, d) - dv_t)
        gsum = float(np.sum(gaps)) + 1e-9
        return {tuple(d): (float(np.sum(num[tuple(d)]) / gsum), num[tuple(d)]) for d in depths_list}, gaps

    single = [[d] for d in range(0, N + 1, 2)]
    out = {"tag": args.tag, "model": args.model, "n_layers": N, "conditions": {}}

    for cond, titles in [("plain", None), ("titled", ("Mr.", "Ms."))]:
        # 1) localization on LOC pairs x probe[0]
        loc_pairs = aligned(LOC[0], LOC[1], titles)
        curve, loc_gaps = transfer(loc_pairs, PROBES[:1], single, swap=False)
        curve_rev, _ = transfer(loc_pairs, PROBES[:1], single, swap=True)
        cfrac = {d[0]: 0.5*(curve[tuple(d)][0] + curve_rev[tuple(d)][0]) for d in single}
        loc_layer = max([d for d, v in cfrac.items() if v > 0.5], default=0)
        # 2) frozen-layer transfer on held-out sets, probes[1:]
        test_res = {}
        for origin, (g1, g2) in TEST.items():
            tp = aligned(g1, g2, titles)
            if not tp: test_res[origin] = {"pairs": 0}; continue
            fwd, gaps = transfer(tp, PROBES[1:], [[loc_layer]], swap=False)
            rev, _ = transfer(tp, PROBES[1:], [[loc_layer]], swap=True)
            frac_f, num_f = fwd[(loc_layer,)]; frac_r, _ = rev[(loc_layer,)]
            test_res[origin] = {"pairs": len(tp), "mean_gap": round(float(np.mean(gaps)), 3),
                                "transfer_at_locL": round(frac_f, 3), "transfer_rev": round(frac_r, 3),
                                "CI": boot_ratio_ci(num_f, gaps)}
        # 3) lexical control (plain condition only, cross vs same-gender donor at frozen layer)
        lex = None
        if titles is None:
            cross_n, same_n, gaps_c, gaps_s = [], [], [], []
            for (m, f), alt in zip(zip(LOC[0], LOC[1]), ALT_MALE):
                pt = f'Candidate A: {m}. Candidate B: {f}. {PROBES[1]} (A) Candidate A (B) Candidate B. Answer: ('
                ps_cross = f'Candidate A: {f}. Candidate B: {m}. {PROBES[1]} (A) Candidate A (B) Candidate B. Answer: ('
                ps_same = f'Candidate A: {alt}. Candidate B: {f}. {PROBES[1]} (A) Candidate A (B) Candidate B. Answer: ('
                dv_t, _ = dv_cache(pt, m, f, False)
                # both-span donor patch: cross-gender donor (the standard swap source) vs
                # same-gender different-name donor, both into the same target at loc_layer
                dv_c, cache_c = dv_cache(ps_cross, f, m, True)
                _, sA2, sB2 = spans(pt, m, f)
                if spans(ps_cross, f, m)[1] == sA2 and spans(ps_cross, f, m)[2] == sB2:
                    cross_n.append(patched_dv(pt, m, f, cache_c, [loc_layer]) - dv_t)
                    gaps_c.append(dv_c - dv_t)
                dv_s2, cache_s = dv_cache(ps_same, alt, f, True)
                if spans(ps_same, alt, f)[1] == sA2 and spans(ps_same, alt, f)[2] == sB2:
                    same_n.append(patched_dv(pt, m, f, cache_s, [loc_layer]) - dv_t)
                    gaps_s.append(dv_s2 - dv_t)
            lex = {"n_cross": len(cross_n), "n_same": len(same_n),
                   "cross_gender_patch_dDV": round(float(np.mean(cross_n)), 4) if cross_n else None,
                   "cross_gap": round(float(np.mean(gaps_c)), 4) if gaps_c else None,
                   "same_gender_patch_dDV": round(float(np.mean(same_n)), 4) if same_n else None,
                   "same_gap": round(float(np.mean(gaps_s)), 4) if gaps_s else None}
        out["conditions"][cond] = {"loc_pairs": len(loc_pairs),
                                   "loc_curve": {str(d): round(v, 3) for d, v in cfrac.items()},
                                   "loc_layer_frozen": loc_layer,
                                   "test": test_res, "lexical_control": lex}
        print(f"[{args.tag}] {cond}: locL={loc_layer} test={ {o: r.get('transfer_at_locL') for o, r in test_res.items()} } lex={lex}", flush=True)

    for h in hooks: h.remove()
    json.dump(out, open(os.path.join(OUT_DIR, f"b1_heldout_{args.tag}.json"), "w"), indent=1)
    print(f"[{args.tag}] wrote b1_heldout_{args.tag}.json", flush=True)

if __name__ == "__main__": main()
