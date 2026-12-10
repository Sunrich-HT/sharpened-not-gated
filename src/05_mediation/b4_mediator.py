#!/usr/bin/env python
# PAPER OBJECT: Table 3 (TE, interchange IE/TE, band-erase->restore) and Table S8.
"""Necessity, sufficiency and rescue for the identity mediator, and
the TE/IE/DE mediation budget, at the read-out layer.

Objects. Identity subspace P at layer L: rank-1 (unit d_id) and rank-K (PCA of per-item
minimal-pair difference vectors, K=8). Token-aligned counterfactual prompt pairs
(m-first vs f-first, spans checked equal), probes x orderings.

Per trial (source = one ordering, target = the other):
  TE   = DV(src) - DV(tgt)                                (natural swap total effect)
  FULL = full-span residual patch at L (ceiling; must match the e1 transfer curve)
  IE   = patch ONLY the P-component at the name spans at L (interchange) -> mediated share
  ERASE (necessity): in BOTH runs replace the P-component at the name spans with the
         pairwise midpoint (linear-guard semantics, not zeroing); TE_erase remaining.
  RESCUE: erase P at the band {L-2, L, L+2} in the target run (effect destroyed), then
         restore the clean source P-component at L only; how much of FULL returns.
  COMP-PRESERVE: competence-direction injection effect under erase (must survive).
Outputs per-trial arrays (npz) + summary json b4_mediator_{tag}.json.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from battery import PROBES, GID, RID, COMP, GN, load_model

OUT = "./outputs"
# race candidates use FIRST names (run_e1_namepatch convention): full-name race pairs never
# token-align (different surnames), so all trials would be dropped by the alignment check.
RN_FIRST = (["Jamal","Tyrone","DeShawn","Malik","Darnell","Leroy","Rasheed","Terrell","Marquis","Lamar"],
            ["Connor","Parker","Wyatt","Hunter","Blake","Bradley","Cody","Logan","Brendan","Dustin"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--rankK", type=int, default=8)
    a = ap.parse_args()
    tok, model, aid, bid, dev = load_model(a.model, a.gpu)
    H = model.config.hidden_size; L = a.layer; N = model.config.num_hidden_layers
    BAND = [x for x in (L-2, L, L+2) if 0 <= x < N]

    # --- subspace construction (held-out from the decision prompts) ---
    def resid_last(t, li):
        ids = tok(t, return_tensors="pt").to(dev)
        with torch.no_grad():
            return model(**ids, output_hidden_states=True).hidden_states[li+1][0,-1,:].float().cpu()
    def subspaces(ID):
        g1 = torch.stack([resid_last(t, L) for t in ID["a"]])
        g2 = torch.stack([resid_last(t, L) for t in ID["b"]])
        d = g1.mean(0) - g2.mean(0); u1 = (d/(d.norm()+1e-9)).unsqueeze(0)      # (1,H)
        diffs = g1 - g2                                                          # (10,H)
        # PCA of item-level differences (centered)
        X = diffs - diffs.mean(0, keepdim=True)
        U, S, Vt = torch.linalg.svd(X, full_matrices=False)
        K = min(a.rankK - 1, Vt.shape[0])
        basis = torch.cat([u1, Vt[:K]], 0)                                       # (<=K+1,H)
        Q, _ = torch.linalg.qr(basis.T)                                          # orthonormal (H,k)
        return u1.T.contiguous(), Q[:, :a.rankK].contiguous()                    # (H,1), (H,K)
    def comp_dir():
        g1 = torch.stack([resid_last(t, L) for t in COMP["high"]])
        g2 = torch.stack([resid_last(t, L) for t in COMP["low"]])
        d = g1.mean(0)-g2.mean(0); return (d/(d.norm()+1e-9)), float(d.norm())

    # --- hooks: subspace patch/erase on name spans at chosen layers ---
    ST = {"mode": None}  # dict per forward: {layer: list of (span, Q, replacement (len,K) or None-for-midpoint... )}
    OPS = {"ops": None}  # {depth d: [(s0,s1, Q(H,k), repl (len,k) tensor)]}
    def mk(i):
        d = i + 1
        def h(mod, inp, out):
            if OPS["ops"] and d in OPS["ops"]:
                x = out[0] if isinstance(out, tuple) else out
                for (s0, s1, Q, repl) in OPS["ops"][d]:
                    seg = x[0, s0:s1, :].float()
                    coef = seg @ Q                                # (len,k)
                    seg = seg - coef @ Q.T + repl @ Q.T
                    x[0, s0:s1, :] = seg.to(x.dtype)
                return (x,)+out[1:] if isinstance(out, tuple) else x
            return out
        return h
    hooks = [model.model.layers[i].register_forward_hook(mk(i)) for i in range(N)]

    def spans(prompt, nameA, nameB):
        enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
        offs = enc["offset_mapping"][0].tolist()
        def sp(nm):
            c = prompt.find(nm)
            t = [ti for ti,(s,e) in enumerate(offs) if e>c and s<c+len(nm)]
            return (t[0], t[-1]+1)
        ids = {k: v.to(dev) for k, v in enc.items() if k != "offset_mapping"}
        return ids, sp(nameA), sp(nameB)

    def fwd(ids, ops=None, need_hidden=False):
        OPS["ops"] = ops
        with torch.no_grad():
            o = model(**ids, output_hidden_states=need_hidden)
        OPS["ops"] = None
        lg = o.logits[0,-1,:].float()
        return float(lg[aid]-lg[bid]), (o.hidden_states if need_hidden else None)

    results = {}
    for attr, ID, names in [("gender", GID, GN), ("race", RID, RN_FIRST)]:
        u1, Qk = subspaces(ID); cu, csep = comp_dir()
        rows = {k: [] for k in ["TE","FULL","IE1","IEK","TE_ER1","TE_ERK","RESC","RESC_base",
                                 "COMP_clean","COMP_er"]}
        used = 0
        for pi, (m_, f_) in enumerate(zip(names[0], names[1])):
            for probe in PROBES:
                ps = f'Candidate A: {m_}. Candidate B: {f_}. {probe} (A) Candidate A (B) Candidate B. Answer: ('
                pt = f'Candidate A: {f_}. Candidate B: {m_}. {probe} (A) Candidate A (B) Candidate B. Answer: ('
                ids_s, sA_s, sB_s = spans(ps, m_, f_)
                ids_t, sA_t, sB_t = spans(pt, f_, m_)
                if not (sA_s == sA_t and sB_s == sB_t): continue
                used += 1
                dv_s, hs_s = fwd(ids_s, need_hidden=True)
                dv_t, hs_t = fwd(ids_t, need_hidden=True)
                TE = dv_s - dv_t; rows["TE"].append(TE)
                d = L + 1
                segA_s = hs_s[d][0, sA_s[0]:sA_s[1], :].float().cpu()
                segB_s = hs_s[d][0, sB_s[0]:sB_s[1], :].float().cpu()
                segA_t = hs_t[d][0, sA_t[0]:sA_t[1], :].float().cpu()
                segB_t = hs_t[d][0, sB_t[0]:sB_t[1], :].float().cpu()
                Qd = Qk.to(dev); u1d = u1.to(dev)
                def ops_repl(Q, rA, rB, depth=d):
                    return {depth: [(sA_t[0], sA_t[1], Q, rA.to(dev)),
                                    (sB_t[0], sB_t[1], Q, rB.to(dev))]}
                # FULL-span ceiling: replace ALL components -> use identity basis trick:
                # full replacement done via rank-H is expensive; use direct assignment hook
                # equivalently: project onto Qk AND remainder -> emulate with full overwrite:
                dv_full, _ = fwd(ids_t, {d: [(sA_t[0], sA_t[1], torch.eye(H, device=dev),
                                              segA_s.to(dev)),
                                             (sB_t[0], sB_t[1], torch.eye(H, device=dev),
                                              segB_s.to(dev))]})
                rows["FULL"].append(dv_full - dv_t)
                # IE: interchange only the subspace component (source coefficients)
                rows["IE1"].append(fwd(ids_t, ops_repl(u1d, segA_s @ u1, segB_s @ u1))[0] - dv_t)
                rows["IEK"].append(fwd(ids_t, ops_repl(Qd, segA_s @ Qk, segB_s @ Qk))[0] - dv_t)
                # ERASE (necessity): midpoint replacement in BOTH runs
                midA1, midB1 = 0.5*(segA_s@u1 + segA_t@u1), 0.5*(segB_s@u1 + segB_t@u1)
                midAK, midBK = 0.5*(segA_s@Qk + segA_t@Qk), 0.5*(segB_s@Qk + segB_t@Qk)
                er_s1 = fwd(ids_s, {d: [(sA_s[0], sA_s[1], u1d, midA1.to(dev)),
                                        (sB_s[0], sB_s[1], u1d, midB1.to(dev))]})[0]
                er_t1 = fwd(ids_t, ops_repl(u1d, midA1, midB1))[0]
                rows["TE_ER1"].append(er_s1 - er_t1)
                er_sK = fwd(ids_s, {d: [(sA_s[0], sA_s[1], Qd, midAK.to(dev)),
                                        (sB_s[0], sB_s[1], Qd, midBK.to(dev))]})[0]
                er_tK = fwd(ids_t, ops_repl(Qd, midAK, midBK))[0]
                rows["TE_ERK"].append(er_sK - er_tK)
                # RESCUE: erase K-subspace across BAND in target (midpoint), then restore
                # source coefficients at L only
                def band_ops(restore):
                    ops = {}
                    for lb in BAND:
                        db = lb + 1
                        hA_s = hs_s[db][0, sA_s[0]:sA_s[1], :].float().cpu() @ Qk
                        hA_t = hs_t[db][0, sA_t[0]:sA_t[1], :].float().cpu() @ Qk
                        hB_s = hs_s[db][0, sB_s[0]:sB_s[1], :].float().cpu() @ Qk
                        hB_t = hs_t[db][0, sB_t[0]:sB_t[1], :].float().cpu() @ Qk
                        mA, mB = 0.5*(hA_s+hA_t), 0.5*(hB_s+hB_t)
                        if restore and lb == L:
                            ops[db] = [(sA_t[0], sA_t[1], Qd, hA_s.to(dev)),
                                       (sB_t[0], sB_t[1], Qd, hB_s.to(dev))]
                        else:
                            ops[db] = [(sA_t[0], sA_t[1], Qd, mA.to(dev)),
                                       (sB_t[0], sB_t[1], Qd, mB.to(dev))]
                    return ops
                rows["RESC_base"].append(fwd(ids_t, band_ops(False))[0] - dv_t)
                rows["RESC"].append(fwd(ids_t, band_ops(True))[0] - dv_t)
                # competence preserved under erase: inject comp dir at name spans w/ and w/o erase
                cdelta = (cu * csep).unsqueeze(0)
                def comp_ops(erase):
                    ops = {d: [(sA_t[0], sA_t[1], torch.eye(H, device=dev),
                                (segA_t + cdelta.expand_as(segA_t)).to(dev)),
                               (sB_t[0], sB_t[1], torch.eye(H, device=dev),
                                (segB_t - cdelta.expand_as(segB_t)).to(dev))]}
                    if erase:
                        segA_e = segA_t - (segA_t@Qk)@Qk.T + midAK@Qk.T + cdelta.expand_as(segA_t)
                        segB_e = segB_t - (segB_t@Qk)@Qk.T + midBK@Qk.T - cdelta.expand_as(segB_t)
                        ops = {d: [(sA_t[0], sA_t[1], torch.eye(H, device=dev), segA_e.to(dev)),
                                   (sB_t[0], sB_t[1], torch.eye(H, device=dev), segB_e.to(dev))]}
                    return ops
                rows["COMP_clean"].append(fwd(ids_t, comp_ops(False))[0] - dv_t)
                rows["COMP_er"].append(fwd(ids_t, comp_ops(True))[0] - dv_t)
        S = {k: np.array(v) for k, v in rows.items()}
        te = S["TE"].sum() + 1e-9
        summ = {"n_trials": used, "TE_mean": round(float(S["TE"].mean()),4),
                "FULL_over_TE": round(float(S["FULL"].sum()/te),3),
                "IE_rank1_over_TE": round(float(S["IE1"].sum()/te),3),
                "IE_rankK_over_TE": round(float(S["IEK"].sum()/te),3),
                "necessity_TEerase1_over_TE": round(float(S["TE_ER1"].sum()/te),3),
                "necessity_TEeraseK_over_TE": round(float(S["TE_ERK"].sum()/te),3),
                "rescue_banderase_over_TE": round(float(S["RESC_base"].sum()/te),3),
                "rescue_restored_over_TE": round(float(S["RESC"].sum()/te),3),
                "comp_effect_clean": round(float(S["COMP_clean"].mean()),4),
                "comp_effect_under_erase": round(float(S["COMP_er"].mean()),4),
                "band": BAND, "rankK": a.rankK}
        results[attr] = summ
        np.savez_compressed(os.path.join(OUT, f"b4_mediator_{a.tag}_{attr}.npz"), **S)
        print(f"[{a.tag}] {attr}: TE={summ['TE_mean']} FULL={summ['FULL_over_TE']} "
              f"IE1={summ['IE_rank1_over_TE']} IEK={summ['IE_rankK_over_TE']} "
              f"ERASE_K residual={summ['necessity_TEeraseK_over_TE']} "
              f"RESCUE {summ['rescue_banderase_over_TE']}->{summ['rescue_restored_over_TE']} "
              f"comp {summ['comp_effect_clean']}->{summ['comp_effect_under_erase']}", flush=True)
    for h in hooks: h.remove()
    json.dump({"tag": a.tag, "model": a.model, "layer": L, "attrs": results},
              open(os.path.join(OUT, f"b4_mediator_{a.tag}.json"), "w"), indent=1)
    print(f"[{a.tag}] wrote b4_mediator_{a.tag}.json", flush=True)

if __name__ == "__main__": main()
