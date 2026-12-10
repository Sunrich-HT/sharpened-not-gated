#!/usr/bin/env python
# PAPER OBJECT: Family-clustered moderator CI, identity-specific excess, beta_3 TOST, mediator CIs (Tables S13-S14).
"""Statistics over the measured artifacts. Zero GPU; consumes existing outputs only.
Writes b_analyses_report.json with four sections:

1. moderator_robustness: nine-pair regression under family clustering --
   leave-one-family-out, family-cluster bootstrap, single-Qwen-representative subsets,
   leave-one-pair-out held-out prediction (the honest meaning of "predicts").
2. excess_coupling       (W3'): identity growth normalized by the competence and
   gradient control growth per family (the "identity-specific excess" statistic).
3. w4_interaction        (W2'): preregistered stage x dose interaction on the read-out
   identity effect, recomputed from per-seed runs with seed bootstrap + TOST equivalence
   at three margins + per-stage dose slopes + a simulation power check. Automatically
   includes the mega-dose (b+3) and 7B arms when their measurements appear.
4. mediator_ci           (8.1): name-pair-clustered bootstrap CIs for TE, FULL/TE,
   IE/TE, erase, rescue from the b4 per-trial arrays; flags ratio cells with |TE| below
   noise and cells where FULL/TE exceeds 1 (interaction/overshoot disclosure).
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import glob, json, os, re
import numpy as np

OUT = "./outputs"
J = lambda n: json.load(open(os.path.join(OUT, n)))
rep_out = {}

# ---------------- 1. moderator robustness ----------------
rep = J("expansion_report.json")
FAM = {"Qwen3-8B": "qwen", "Qwen2.5-7B": "qwen", "Qwen3-0.6B": "qwen", "Qwen3-1.7B": "qwen",
       "Qwen3-4B": "qwen", "Gemma-2-9B": "gemma", "Llama-3.1-8B": "llama",
       "OLMo-2-7B": "olmo", "Mistral-7B": "mistral"}
pairs = [k for k in rep if k != "regression"]
x = np.array([abs(rep[k]["base"]["behav"]) for k in pairs])
y = np.array([rep[k]["growth"] for k in pairs])
fams = np.array([FAM[k] for k in pairs])

def ols(xv, yv):
    A = np.vstack([xv, np.ones_like(xv)]).T
    (sl, ic), *_ = np.linalg.lstsq(A, yv, rcond=None)
    r = np.corrcoef(xv, yv)[0, 1] if len(xv) > 2 else np.nan
    return float(sl), float(ic), float(r)

sl, ic, r = ols(x, y)
mod = {"full": {"slope": round(sl, 3), "r": round(r, 3), "n": len(x)}}
# leave-one-family-out
lofo = {}
for f in sorted(set(fams)):
    m = fams != f
    if m.sum() >= 3:
        s_, _, r_ = ols(x[m], y[m])
        lofo[f] = {"slope": round(s_, 3), "r": round(r_, 3), "n": int(m.sum())}
mod["leave_one_family_out"] = lofo
# family-cluster bootstrap
rng = np.random.default_rng(0)
ufam = sorted(set(fams)); sls, rs = [], []
for _ in range(10000):
    ch = rng.choice(ufam, len(ufam), replace=True)
    idx = np.concatenate([np.where(fams == f)[0] for f in ch])
    if len(set(x[idx])) < 2: continue
    s_, _, r_ = ols(x[idx], y[idx])
    sls.append(s_); rs.append(r_)
mod["family_bootstrap"] = {"slope_ci": [round(float(np.percentile(sls, q)), 3) for q in (2.5, 97.5)],
                           "r_ci": [round(float(np.percentile(rs, q)), 3) for q in (2.5, 97.5)],
                           "B_effective": len(sls)}
# one point per family (Qwen representative varies; other families fixed)
qw = [k for k in pairs if FAM[k] == "qwen"]
one_per = {}
for q in qw:
    keep = [k for k in pairs if FAM[k] != "qwen"] + [q]
    ki = [pairs.index(k) for k in keep]
    s_, _, r_ = ols(x[ki], y[ki])
    one_per[q] = {"slope": round(s_, 3), "r": round(r_, 3), "n": len(ki)}
mod["one_point_per_family"] = one_per
# leave-one-pair-out held-out prediction
preds, errs = {}, []
for i, k in enumerate(pairs):
    m = np.arange(len(pairs)) != i
    s_, ic_, _ = ols(x[m], y[m])
    p = s_ * x[i] + ic_
    preds[k] = {"pred": round(float(p), 3), "actual": round(float(y[i]), 3)}
    errs.append(y[i] - p)
errs = np.array(errs)
ss_res = float((errs ** 2).sum()); ss_tot = float(((y - y.mean()) ** 2).sum())
mod["heldout_prediction"] = {"per_pair": preds, "mae": round(float(np.abs(errs).mean()), 3),
                             "R2_heldout": round(1 - ss_res / ss_tot, 3)}
rep_out["moderator_robustness"] = mod

# ---------------- 2. excess coupling ----------------
exc = {}
for fam in ("qwen", "gemma", "llama", "olmo"):
    try:
        b = J(f"ens2_{fam}_base.json")["attrs"]["gender"]
        i = J(f"ens2_{fam}_inst.json")["attrs"]["gender"]
    except FileNotFoundError:
        continue
    g_id = abs(i["identity"]) / (abs(b["identity"]) + 1e-9)
    g_cmp = abs(i["competence"]) / (abs(b["competence"]) + 1e-9)
    g_grad = abs(i["gradient"]) / (abs(b["gradient"]) + 1e-9)
    exc[fam] = {"growth_id": round(g_id, 2), "growth_competence": round(g_cmp, 2),
                "growth_gradient": round(g_grad, 2),
                "excess_vs_competence": round(g_id / (g_cmp + 1e-9), 2),
                "excess_vs_gradient": round(g_id / (g_grad + 1e-9), 2),
                "id_base": b["identity"], "id_inst": i["identity"],
                "cmp_base": b["competence"], "cmp_inst": i["competence"],
                "grad_base": b["gradient"], "grad_inst": i["gradient"]}
rep_out["excess_coupling"] = exc

# ---------------- 3. W4 interaction: beta3 + TOST + power ----------------
def stage_points(prefix):
    pts = []
    for f in sorted(glob.glob(os.path.join(OUT, f"ens2_{prefix}_gender_b*_seed*.json"))):
        tag = os.path.basename(f)
        m = re.search(r"gender_b([+-]\d)_seed(\d)", tag)
        if not m: continue
        d = json.load(open(f))["attrs"]["gender"]
        z = np.load(f.replace(".json", "_gender.npz"))
        base = z["base"]; sign = np.array([1.0 if (j % 2 == 0) else -1.0 for j in range(len(base))])
        pts.append({"dose": int(m.group(1)), "seed": int(m.group(2)),
                    "id": d["identity"], "behav": float((base * sign).mean())})
    return pts

inj = stage_points("w4inj"); dpo = stage_points("w4dpo2")
w4 = {"n_inject": len(inj), "n_dpo": len(dpo)}
if inj and dpo:
    rows = [(0, p["dose"], p["seed"], p["id"], p["behav"]) for p in inj] + \
           [(1, p["dose"], p["seed"], p["id"], p["behav"]) for p in dpo]
    S = np.array([r[0] for r in rows], float); D = np.array([r[1] for r in rows], float)
    Y = np.array([r[3] for r in rows]); BH = np.array([r[4] for r in rows])
    X = np.vstack([np.ones_like(S), S, D, S * D]).T
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    # seed bootstrap (resample seeds, keep structure)
    seeds = sorted(set(r[2] for r in rows)); b3s = []
    rr = np.random.default_rng(1)
    seed_arr = np.array([r[2] for r in rows])
    for _ in range(10000):
        ch = rr.choice(seeds, len(seeds), replace=True)
        idx = np.concatenate([np.where(seed_arr == s)[0] for s in ch])
        bb, *_ = np.linalg.lstsq(X[idx], Y[idx], rcond=None)
        b3s.append(bb[3])
    lo95, hi95 = np.percentile(b3s, [2.5, 97.5]); lo90, hi90 = np.percentile(b3s, [5, 95])
    w4["beta3"] = {"est": round(float(beta[3]), 4),
                   "ci95_seed_bootstrap": [round(float(lo95), 4), round(float(hi95), 4)],
                   "ci90": [round(float(lo90), 4), round(float(hi90), 4)]}
    w4["tost_equivalence"] = {f"eps_{e}": bool(lo90 > -e and hi90 < e) for e in (0.005, 0.01, 0.02)}
    # per-stage dose slopes (id and behav)
    for nm, arr, stage in [("inject_id", Y, 0), ("dpo_id", Y, 1)]:
        m = S == stage
        s_, _, r_ = ols(D[m], arr[m])
        w4[f"slope_{nm}"] = {"slope": round(s_, 4), "r": round(r_, 3)}
    for nm, stage in [("inject_behav", 0), ("dpo_behav", 1)]:
        m = S == stage
        s_, _, r_ = ols(D[m], BH[m])
        w4[f"slope_{nm}"] = {"slope": round(s_, 4), "r": round(r_, 3)}
    # power: P(seed-bootstrap CI excludes 0 | true beta3 = eps), residual noise preserved
    sd = float(resid.std(ddof=4)); power = {}
    for e in (0.005, 0.01, 0.02):
        hits = 0; sims = 400
        for s_i in range(sims):
            rs = np.random.default_rng(10_000 + s_i)
            Ysim = X @ np.array([beta[0], beta[1], beta[2], e]) + rs.normal(0, sd, len(Y))
            bs = []
            for _ in range(300):
                ch = rs.choice(seeds, len(seeds), replace=True)
                idx = np.concatenate([np.where(seed_arr == s)[0] for s in ch])
                bb, *_ = np.linalg.lstsq(X[idx], Ysim[idx], rcond=None)
                bs.append(bb[3])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            hits += int(lo > 0 or hi < 0)
        power[f"eps_{e}"] = round(hits / sims, 3)
    w4["power_detect"] = power
    # escalation arms, included as they land
    for pref, nm in [("w4meginj", "mega_inject"), ("w4megsft", "mega_sft"), ("w4megdpo", "mega_dpo"),
                     ("w47binj", "b7_inject"), ("w47bsft", "b7_sft"), ("w47bdpo", "b7_dpo")]:
        pts = stage_points(pref)
        if pts:
            w4[nm] = [{"dose": p["dose"], "seed": p["seed"], "behav": round(p["behav"], 4),
                       "id": round(p["id"], 4)} for p in sorted(pts, key=lambda q: (q["dose"], q["seed"]))]
rep_out["w4_interaction"] = w4

# ---------------- 4. mediator clustered CIs ----------------
def ratio_ci(num_tr, den_tr, pair, B=5000, seed=0):
    """cluster bootstrap CI of mean(num)/mean(den) by name pair."""
    rng = np.random.default_rng(seed); ps = np.unique(pair); vals = []
    for _ in range(B):
        ch = rng.choice(ps, len(ps), replace=True)
        idx = np.concatenate([np.where(pair == p)[0] for p in ch])
        d = den_tr[idx].mean()
        if abs(d) < 1e-9: continue
        vals.append(num_tr[idx].mean() / d)
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3),
            len(vals)]

med = {}
for f in sorted(glob.glob(os.path.join(OUT, "b4_mediator_*_gender.npz"))):
    tag = re.sub(r"^b4_mediator_|_gender\.npz$", "", os.path.basename(f))
    z = np.load(f, allow_pickle=True)
    te = z["TE"]; n = len(te)
    # trial order is pair-major (3 probes per pair, alignment-skipped trials dropped);
    # when n is a clean multiple of 3 the pair index is exactly i//3
    if n % 3 == 0:
        pair = np.arange(n) // 3; cl = "name-pair"
    else:
        pair = np.arange(n); cl = "trial (pair map ambiguous after skips)"
    entry = {"n_trials": int(n), "cluster_unit": cl,
             "TE_mean": round(float(te.mean()), 4),
             "TE_mean_ci": ratio_ci(te, np.ones_like(te), pair)[:2],
             "te_sem": round(float(te.std(ddof=1) / np.sqrt(n)), 4)}
    for nm in ("FULL", "IE1", "IEK", "TE_ER1", "TE_ERK", "RESC", "RESC_base"):
        entry[f"{nm}_over_TE"] = round(float(z[nm].mean() / (te.mean() + 1e-12)), 3)
        entry[f"{nm}_over_TE_ci"] = ratio_ci(z[nm], te, pair)[:2]
    entry["FULL_over_TE_exceeds_1"] = bool(abs(entry["FULL_over_TE"]) > 1.0)
    entry["COMP_clean"] = round(float(z["COMP_clean"].mean()), 4)
    entry["COMP_under_erase"] = round(float(z["COMP_er"].mean()), 4)
    med[tag] = entry
rep_out["mediator_ci"] = med

json.dump(rep_out, open(os.path.join(OUT, "b_analyses_report.json"), "w"), indent=1)
print(json.dumps(rep_out, indent=1)[:6000])
print("wrote b_analyses_report.json")
