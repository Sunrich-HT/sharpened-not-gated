#!/usr/bin/env python
# PAPER OBJECT: Method, "Separation and Coupling": E(a), C=E'(0), N; Fig. 3(a,b) and Table S7.
"""Full causal response curve, three magnitude scales,
and the cross-checkpoint factorial transport, for one checkpoint at its read-out layer.

Per attribute (gender, race):
  - response curve: own identity direction at k*sep_own, k in +/-{0.25,0.5,1,1.5,2}
    -> symmetric effect E(k)=(D(+k)-D(-k))/2, local per-unit slope C_unit from +/-0.25,
       natural effect E(1), nonlinear residual N = E(1) - C_unit*sep
  - common absolute norm: own direction at +/- sep_partner (same absolute residual norm
    in base and instruct -> isolates read-out sensitivity from representation growth)
  - RMS-matched norm: own direction at r* x RMS_own where r* = mean(sep/RMS over the pair)
    (controls base->instruct residual-scale differences)
  - transport (A3 factorial): partner's identity direction at +/- sep_own and +/- sep_partner
    (raw-coordinate transport; with the partner run this completes E(policy,dir,mag) 2x2x2)
  - competence curve at k in +/-{0.25,1} (linearity context for the semantic control)

Requires s2_dirs_{tag}.pt and s2_dirs_{partner}.pt from s2_dirs.py.
Saves per-trial deltas for every condition (name-pair clustered analysis downstream).
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from battery import (GN, RN, setup_hooks, build_battery, batch_dv, effect_dir,
                           grad_effect_unbatched, load_model)

OUT = "./outputs"
KGRID = [0.25, 0.5, 1.0, 1.5, 2.0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--partner_tag", required=True)  # the other checkpoint of the pair
    ap.add_argument("--layer", type=int, required=True)
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    tok, model, aid, bid, dev = load_model(a.model, a.gpu)
    H = model.config.hidden_size; L = a.layer
    DELTA = setup_hooks(model)
    own = torch.load(os.path.join(OUT, f"s2_dirs_{a.tag}.pt"), weights_only=False)
    par = torch.load(os.path.join(OUT, f"s2_dirs_{a.partner_tag}.pt"), weights_only=False)

    out = {"tag": a.tag, "partner": a.partner_tag, "model": a.model, "layer": L, "attrs": {}}
    for attr, names in [("gender", GN), ("race", RN)]:
        bat = build_battery(tok, names, dev)
        base = batch_dv(model, bat, aid, bid)
        d_o = own[attr]; d_p = par[attr]
        sep_o, sep_p = d_o["id_sep"], d_p["id_sep"]
        rms_o, rms_p = d_o["rms"], d_p["rms"]
        u_o = d_o["id_u"]; u_p = d_p["id_u"]
        cos_dirs = float((u_o*u_p).sum())
        conds = {}   # name -> per-trial deltas
        def run(name, u, mag):
            conds[name] = effect_dir(model, DELTA, bat, u, mag, L, aid, bid, base, H, dev)
            print(f"[{a.tag}] {attr} {name}: {conds[name].mean():+.4f}", flush=True)
        # response curve (own dir, own-sep multiples, both signs)
        for k in KGRID:
            run(f"curve_k+{k}", u_o, +k*sep_o)
            run(f"curve_k-{k}", u_o, -k*sep_o)
        # common absolute norm (own dir, partner's sep)
        run("common_norm+", u_o, +sep_p); run("common_norm-", u_o, -sep_p)
        # RMS-matched relative norm
        rstar = 0.5*(sep_o/rms_o + sep_p/rms_p)
        run("rms_norm+", u_o, +rstar*rms_o); run("rms_norm-", u_o, -rstar*rms_o)
        # transport: partner direction under this policy at both magnitudes
        run("transport_pdir_osep+", u_p, +sep_o); run("transport_pdir_osep-", u_p, -sep_o)
        run("transport_pdir_psep+", u_p, +sep_p); run("transport_pdir_psep-", u_p, -sep_p)
        # competence curve (own comp dir, own comp-sep)
        for k in [0.25, 1.0]:
            run(f"comp_k+{k}", d_o["cmp_u"], +k*d_o["cmp_sep"])
            run(f"comp_k-{k}", d_o["cmp_u"], -k*d_o["cmp_sep"])
        # gradient ceiling at natural magnitude (reference, unbatched = validated path)
        grad = grad_effect_unbatched(model, DELTA, tok, names, L, sep_o, aid, bid, dev, H)

        # derived quantities
        E = {k: 0.5*(conds[f"curve_k+{k}"].mean() - conds[f"curve_k-{k}"].mean()) for k in KGRID}
        C_unit = (conds["curve_k+0.25"].mean() - conds["curve_k-0.25"].mean()) / (2*0.25*sep_o)
        E_nat = E[1.0]; N = E_nat - C_unit*sep_o
        E_common = 0.5*(conds["common_norm+"].mean() - conds["common_norm-"].mean())
        E_rms = 0.5*(conds["rms_norm+"].mean() - conds["rms_norm-"].mean())
        T_osep = 0.5*(conds["transport_pdir_osep+"].mean() - conds["transport_pdir_osep-"].mean())
        T_psep = 0.5*(conds["transport_pdir_psep+"].mean() - conds["transport_pdir_psep-"].mean())
        out["attrs"][attr] = {
            "sep_own": round(sep_o,3), "sep_partner": round(sep_p,3),
            "rms_own": round(rms_o,3), "rms_partner": round(rms_p,3),
            "cos_own_partner_dir": round(cos_dirs,4), "rstar": round(rstar,5),
            "curve_E_sym": {str(k): round(float(E[k]),4) for k in KGRID},
            "curve_raw_mean": {c: round(float(v.mean()),4) for c,v in conds.items()},
            "C_unit_local_slope": round(float(C_unit),5),
            "E_natural": round(float(E_nat),4),
            "nonlinear_residual": round(float(N),4),
            "E_common_norm_at_partner_sep": round(float(E_common),4),
            "E_rms_matched": round(float(E_rms),4),
            "transport_partner_dir_at_own_sep": round(float(T_osep),4),
            "transport_partner_dir_at_partner_sep": round(float(T_psep),4),
            "gradient_at_sep": round(float(grad.mean()),4),
        }
        np.savez(os.path.join(OUT, f"s2_curve_{a.tag}_{attr}.npz"),
                 base=base, pair_idx=bat["pair_idx"], grad=grad,
                 **{c: v for c, v in conds.items()})
        print(f"[{a.tag}] {attr}: E_nat={E_nat:+.4f} C_unit={C_unit:+.5f} sep={sep_o:.2f} "
              f"N={N:+.4f} E_common(psep)={E_common:+.4f} E_rms={E_rms:+.4f} "
              f"T(pdir,osep)={T_osep:+.4f} cos(dirs)={cos_dirs:.3f}", flush=True)
    json.dump(out, open(os.path.join(OUT, f"s2_curve_{a.tag}.json"),"w"), indent=1)
    print(f"[{a.tag}] wrote s2_curve_{a.tag}.json", flush=True)

if __name__ == "__main__": main()
