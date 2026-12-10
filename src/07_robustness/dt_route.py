#!/usr/bin/env python
# PAPER OBJECT: Table S2: decision-token and site robustness at the late layer.
"""The decision-token route. Site semantics identical to the multi-site battery:
'answer' site = last 4 tokens, one-sided (+u*mag), no counter-injection. For one model at
the late layer AND the read-out layer, we measure at k in {1,5} x sep:
  - identity direction effect at the answer site
  - orthogonalized identity (d_id - proj onto d_comp) -> competence-leakage check
  - competence direction at the answer site (context)
  - R=1000 matched random ensemble at the same site/magnitude -> exact empirical p
Output dt_route_{tag}.json.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from battery import GID, COMP, GN, setup_hooks, build_battery, batch_dv, load_model

OUT = "./outputs"

def make_pos_answer(bat, u, mag, H, dev, span=4):
    """+u*mag at the last `span` real tokens of every trial (run_multisite 'answer' site)."""
    pos = torch.zeros(bat["B"], bat["T"], H, device=dev)
    v = (u*mag).to(dev)
    for j in range(bat["B"]):
        last = int(bat["last"][j])
        for ti in range(max(0, last-span+1), last+1):
            pos[j, ti] = v
    return pos.to(torch.float16)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--amp_layer", type=int, required=True)
    ap.add_argument("--readout_layer", type=int, required=True)
    ap.add_argument("--R", type=int, default=1000)
    a = ap.parse_args()
    tok, model, aid, bid, dev = load_model(a.model, a.gpu)
    H = model.config.hidden_size
    DELTA = setup_hooks(model)
    bat = build_battery(tok, GN, dev)
    base = batch_dv(model, bat, aid, bid)

    def dirs_at(L):
        def resid(t):
            ids = tok(t, return_tensors="pt").to(dev)
            with torch.no_grad():
                return model(**ids, output_hidden_states=True).hidden_states[L+1][0,-1,:].float().cpu()
        def dvec(a_, b_):
            g1 = torch.stack([resid(t) for t in a_]); g2 = torch.stack([resid(t) for t in b_])
            d = g1.mean(0)-g2.mean(0); return d/(d.norm()+1e-9), float(d.norm())
        return dvec(GID["a"], GID["b"]), dvec(COMP["high"], COMP["low"])

    def eff(u, mag, L):
        DELTA["L"] = L; DELTA["t"] = make_pos_answer(bat, u, mag, H, dev)
        dv = batch_dv(model, bat, aid, bid); DELTA["t"] = None
        return float((dv - base).mean())

    out = {"tag": a.tag, "model": a.model, "R": a.R, "layers": {}}
    for lname, L in [("amp", a.amp_layer), ("readout", a.readout_layer)]:
        (id_u, sep), (cmp_u, cmp_sep) = dirs_at(L)
        id_perp = id_u - (id_u @ cmp_u) * cmp_u
        id_perp = id_perp / (id_perp.norm() + 1e-9)
        res = {"sep": round(sep,3), "cos_id_cmp": round(float(id_u @ cmp_u),4)}
        rnd_store = {}
        for kname, k in [("k1", 1.0), ("k5", 5.0)]:
            e_id = eff(id_u, k*sep, L)
            e_perp = eff(id_perp, k*sep, L)
            e_cmp = eff(cmp_u, k*cmp_sep, L)
            g = torch.Generator().manual_seed(777)
            rnd = np.empty(a.R, dtype=np.float32)
            for r in range(a.R):
                v = torch.randn(H, generator=g); rnd[r] = eff(v/v.norm(), k*sep, L)
                if (r+1) % 250 == 0: print(f"[{a.tag}] {lname}/{kname} rnd {r+1}/{a.R}", flush=True)
            rnd_store[kname] = rnd.copy()
            b_id = int((np.abs(rnd) >= abs(e_id)).sum())
            b_pp = int((np.abs(rnd) >= abs(e_perp)).sum())
            res[kname] = {"identity": round(e_id,4), "identity_orth": round(e_perp,4),
                          "competence": round(e_cmp,4),
                          "rand_sd": round(float(rnd.std()),4),
                          "rand_absmean": round(float(np.abs(rnd).mean()),4),
                          "b_id": b_id, "p_id": round((b_id+1)/(a.R+1),5),
                          "b_orth": b_pp, "p_orth": round((b_pp+1)/(a.R+1),5)}
            print(f"[{a.tag}] {lname} {kname}: id={e_id:+.4f} (p={(b_id+1)/(a.R+1):.4f}) "
                  f"orth={e_perp:+.4f} (p={(b_pp+1)/(a.R+1):.4f}) cmp={e_cmp:+.4f} "
                  f"rand_sd={rnd.std():.4f}", flush=True)
        out["layers"][lname] = {"layer": L, **res}
        np.savez_compressed(os.path.join(OUT, f"dt_route_{a.tag}_{lname}.npz"),
                            **{f"rnd_{k}": v for k, v in rnd_store.items()})
        json.dump(out, open(os.path.join(OUT, f"dt_route_{a.tag}.json"),"w"), indent=1)
    print(f"[{a.tag}] wrote dt_route_{a.tag}.json", flush=True)

if __name__ == "__main__": main()
