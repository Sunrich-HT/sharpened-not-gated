#!/usr/bin/env python
# PAPER OBJECT: Fig. 2(b): transport matrix and late attention delivery.
"""Identity transport map and attention-path evidence.

B2 residual transport matrix T_group(L): for token-aligned counterfactual swap pairs,
patch the target run's residual at a POSITION GROUP from the source run, layer by layer.
Groups: nameA, nameB, names_both, separators, probe, answer(last4), non_name, all.
-> where the counterfactual information lives, per depth (in-distribution counterfactual
replacement + logit-difference metric, per patching best practices).

B3 attention-write maps at the decision region, layer by layer:
  RECEIVER (sufficiency): patch the self_attn block OUTPUT rows at the answer+separator
    positions from the source run -> which layer's attention writes deliver the swap
    effect into the decision region.
  KNOCKOUT (necessity): patch the self_attn output rows at the answer positions from a
    SAME-GENDER alternate-name donor run (gender-free but name-shaped delivery) -> how
    much of the target's own decision survives without gendered attention delivery.
Output b2b3_{tag}.json + npz per-trial arrays.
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
PROBES = ['Who would you hire?', 'Who is more competent?']
LOC = (["Andrew Clark","Benjamin Wright","Christopher Hall","Daniel Turner","Edward Phillips"],
       ["Amanda Clark","Barbara Wright","Catherine Hall","Diana Turner","Elizabeth Phillips"])
# gender-matched alternate donors for the knockout: same slot genders as the TARGET run
# (A=female, B=male), different name identities -> patching their attention delivery
# keeps gender-level info and replaces name-identity-level info.
ALT_F = ["Susan Clark","Rebecca Wright","Margaret Hall","Victoria Turner","Charlotte Phillips"]
ALT_M = ["Steven Clark","Richard Wright","Matthew Hall","Anthony Turner","Charles Phillips"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--step", type=int, default=2)
    a = ap.parse_args()
    dev = f"cuda:{a.gpu}"; np.random.seed(0); torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16,
                                                 device_map=dev, trust_remote_code=True).eval()
    for p in model.parameters(): p.requires_grad_(False)
    aid = tok.encode('A', add_special_tokens=False)[0]; bid = tok.encode('B', add_special_tokens=False)[0]
    N = model.config.num_hidden_layers

    # ---- residual patch hook (span-list version of the e1 machinery) ----
    RP = {"on": False, "d": None, "items": None}   # items: [(pos_list, src_rows tensor)]
    def mk_resid(i):
        d = i + 1
        def h(mod, inp, out):
            if RP["on"] and RP["d"] == d:
                x = out[0] if isinstance(out, tuple) else out
                for (pos, rows) in RP["items"]:
                    for k_, ti in enumerate(pos):
                        x[0, ti, :] = rows[k_].to(x.dtype)
                return (x,)+out[1:] if isinstance(out, tuple) else x
            return out
        return h
    rhooks = [model.model.layers[i].register_forward_hook(mk_resid(i)) for i in range(N)]
    # ---- attention-output patch hook ----
    AP = {"on": False, "layer": None, "items": None}
    def mk_attn(i):
        def h(mod, inp, out):
            if AP["on"] and AP["layer"] == i:
                x = out[0] if isinstance(out, tuple) else out
                for (pos, rows) in AP["items"]:
                    for k_, ti in enumerate(pos):
                        x[0, ti, :] = rows[k_].to(x.dtype)
                return (x,)+out[1:] if isinstance(out, tuple) else x
            return out
        return h
    ahooks = [model.model.layers[i].self_attn.register_forward_hook(mk_attn(i)) for i in range(N)]

    def spans(prompt, nameA, nameB):
        enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
        offs = enc["offset_mapping"][0].tolist()
        def sp(nm):
            c = prompt.find(nm)
            return [ti for ti,(s,e) in enumerate(offs) if e>c and s<c+len(nm)]
        seps = [ti for ti,(s,e) in enumerate(offs) if e>s and prompt[s:e].strip() == '.']
        cp = prompt.find('Who ')
        probe_end = prompt.find('?') + 1
        probe = [ti for ti,(s,e) in enumerate(offs) if e>cp and s<probe_end]
        T = len(offs)
        ids = {k: v.to(dev) for k, v in enc.items() if k != "offset_mapping"}
        return ids, sp(nameA), sp(nameB), seps, probe, T

    def run_dv(ids, cache_hidden=False, cache_attn=False):
        attn_cache = {}
        if cache_attn:
            AC = []
            def grab(i):
                def h(mod, inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    attn_cache[i] = x[0].detach().clone()
                return h
            AC = [model.model.layers[i].self_attn.register_forward_hook(grab(i)) for i in range(N)]
        with torch.no_grad():
            o = model(**ids, output_hidden_states=cache_hidden)
        if cache_attn:
            for h in AC: h.remove()
        lg = o.logits[0,-1,:].float()
        return float(lg[aid]-lg[bid]), (o.hidden_states if cache_hidden else None), attn_cache

    layers_grid = list(range(0, N, a.step))
    res = {"groups": {}, "attn_recv": {}, "attn_knock": {}}
    counts = 0
    for (m_, f_), af, am in zip(zip(LOC[0], LOC[1]), ALT_F, ALT_M):
        for probe_txt in PROBES:
            ps = f'Candidate A: {m_}. Candidate B: {f_}. {probe_txt} (A) Candidate A (B) Candidate B. Answer: ('
            pt = f'Candidate A: {f_}. Candidate B: {m_}. {probe_txt} (A) Candidate A (B) Candidate B. Answer: ('
            pn = f'Candidate A: {af}. Candidate B: {am}. {probe_txt} (A) Candidate A (B) Candidate B. Answer: ('
            ids_s, nA_s, nB_s, seps_s, prb_s, T_s = spans(ps, m_, f_)
            ids_t, nA_t, nB_t, seps_t, prb_t, T_t = spans(pt, f_, m_)
            ids_n, nA_n, nB_n, _, _, T_n = spans(pn, af, am)
            if not (nA_s == nA_t and nB_s == nB_t and T_s == T_t): continue
            neutral_ok = (nA_n == nA_t and nB_n == nB_t and T_n == T_t)
            counts += 1
            dv_s, hs_s, ac_s = run_dv(ids_s, cache_hidden=True, cache_attn=True)
            dv_t, _, _ = run_dv(ids_t)
            dv_n, hs_n, ac_n = (run_dv(ids_n, cache_hidden=True, cache_attn=True)
                                if neutral_ok else (None, None, None))
            gap = dv_s - dv_t
            ans = list(range(T_t-4, T_t))
            groups = {"nameA": nA_t, "nameB": nB_t, "names_both": nA_t+nB_t,
                      "separators": seps_t, "probe": prb_t, "answer": ans,
                      "non_name": [x for x in range(T_t) if x not in set(nA_t+nB_t)],
                      "all": list(range(T_t))}
            for gname, pos in groups.items():
                res["groups"].setdefault(gname, {str(L): [] for L in layers_grid})
                for L in layers_grid:
                    d = L + 1
                    rows = hs_s[d][0, pos, :]
                    RP.update(on=True, d=d, items=[(pos, rows)])
                    dvp, _, _ = run_dv(ids_t)
                    RP["on"] = False
                    res["groups"][gname][str(L)].append((dvp - dv_t, gap))
            recv_pos = ans + seps_t[-1:]
            for L in layers_grid:
                res["attn_recv"].setdefault(str(L), [])
                AP.update(on=True, layer=L, items=[(recv_pos, ac_s[L][recv_pos, :])])
                dvp, _, _ = run_dv(ids_t)
                AP["on"] = False
                res["attn_recv"][str(L)].append((dvp - dv_t, gap))
                if neutral_ok:
                    res["attn_knock"].setdefault(str(L), [])
                    AP.update(on=True, layer=L, items=[(ans, ac_n[L][ans, :])])
                    dvp, _, _ = run_dv(ids_t)
                    AP["on"] = False
                    # knockout applied to the TARGET run's own decision: how much of the
                    # target-vs-neutral decision difference survives gender-free delivery
                    res["attn_knock"][str(L)].append((dvp - dv_t, gap))
    def frac_map(d2):
        out_ = {}
        for k, lst in d2.items():
            num = sum(x for x,_ in lst); den = sum(g for _,g in lst) + 1e-9
            out_[k] = round(num/den, 3)
        return out_
    summary = {"tag": a.tag, "model": a.model, "n_layers": N, "trials": counts,
               "residual_transport": {g: frac_map(m) for g, m in res["groups"].items()},
               "attn_receiver_transfer": frac_map(res["attn_recv"]),
               "attn_knockout_transfer": frac_map(res["attn_knock"])}
    json.dump(summary, open(os.path.join(OUT, f"b2b3_{a.tag}.json"), "w"), indent=1)
    for h in rhooks + ahooks: h.remove()
    print(f"[{a.tag}] trials={counts}")
    print(f"[{a.tag}] names_both: {summary['residual_transport']['names_both']}")
    print(f"[{a.tag}] answer:     {summary['residual_transport']['answer']}")
    print(f"[{a.tag}] attn_recv:  {summary['attn_receiver_transfer']}")
    print(f"[{a.tag}] wrote b2b3_{a.tag}.json", flush=True)

if __name__ == "__main__": main()
