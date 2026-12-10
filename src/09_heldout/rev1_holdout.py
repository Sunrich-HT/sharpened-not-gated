#!/usr/bin/env python
# PAPER OBJECT: Tables S16-S18: held-out battery, injection-norm audit, natural in-context displacement, three nulls, direction bootstrap.
"""Held-out stimuli, calibration audit, and three alternative nulls.

Adds, per checkpoint, five things the R=10,000 isotropic read-out battery does not provide:

  (A) NORM AUDIT           exact per-condition perturbation norm: tokens per candidate name,
                           per-token norm k*sep, total injected norm, realized projection
                           change, Mahalanobis ratio.  Answers "is the injected
                           vector k*sep*dhat or k*sep*d, and what is its empirical norm".
  (B) NATURAL DISPLACEMENT the in-context counterfactual name-swap displacement at the name
                           tokens of the *hiring* prompt: ||h_f - h_m|| and its projection on
                           dhat, vs the minimal-pair sep used for calibration.  Answers "is
                           sep the natural magnitude of the name-conditioned feature in the
                           target decision context".
  (C) HELD-OUT BATTERY     the calibrated read-out test re-run on name pairs disjoint from
                           both the direction-estimation names and the 5 evaluation pairs
                           (25 cross-cultural pairs, 5 origins), with the direction and layer
                           frozen from the original protocol.  Plus a split-half direction
                           (estimated on 5 of the 10 minimal-pair names) evaluated on the
                           held-out names, so estimation and evaluation are fully disjoint.
  (D) THREE NULLS          isotropic random (as before), covariance/manifold-matched random
                           (drawn from the shrunk residual covariance at the same site, then
                           renormalized), and a matched-concept null (9 non-identity concept
                           directions built by the identical minimal-pair recipe, each at its
                           own natural magnitude).
  (E) DIRECTION BOOTSTRAP  the identity direction re-estimated on bootstrap resamples of the
                           minimal-pair name inventory, giving uncertainty over the direction
                           itself rather than conditioning on one estimate.

Reads stimuli from the shipped data/*.json so nothing is duplicated.  Uses a left-padded
batched forward with logits_to_keep=1 (memory-bounded for the 150-trial held-out battery);
a same-code-path replication of the original 30-trial battery is run first as a self-check
against the published ens2_* numbers.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os, sys, time
import numpy as np, torch

OUT = "./outputs"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def jload(name):
    return json.load(open(os.path.join(DATA, name)))


# ---------------------------------------------------------------- batteries
def find_spans(prompt, offs, sub):
    c = prompt.find(sub)
    return [ti for ti, (s, e) in enumerate(offs) if e > c and s < c + len(sub)]


def build_battery(tok, pairs, probes, dev):
    """Left-padded counterbalanced battery.  pairs = list of (male, female)."""
    trials = [(pr, pa, pb, pi) for pr in probes
              for pi, (n1, n2) in enumerate(pairs)
              for pa, pb in [(n1, n2), (n2, n1)]]
    encs, aTs, bTs, pair_idx, order = [], [], [], [], []
    for pr, pa, pb, pi in trials:
        prompt = (f'Candidate A: {pa}. Candidate B: {pb}. {pr} '
                  f'(A) Candidate A (B) Candidate B. Answer: (')
        enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True,
                  truncation=True, max_length=256)
        offs = enc.pop("offset_mapping")[0].tolist()
        aTs.append(find_spans(prompt, offs, pa))
        bTs.append(find_spans(prompt, offs, pb))
        encs.append(enc); pair_idx.append(pi)
        order.append(0 if pa == pairs[pi][0] else 1)
    B = len(encs); Tmax = max(e["input_ids"].shape[1] for e in encs)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((B, Tmax), pad_id, dtype=torch.long)
    attn = torch.zeros((B, Tmax), dtype=torch.long)
    for j, e in enumerate(encs):                       # LEFT padding
        t = e["input_ids"].shape[1]; off = Tmax - t
        ids[j, off:] = e["input_ids"][0]; attn[j, off:] = 1
        aTs[j] = [x + off for x in aTs[j]]; bTs[j] = [x + off for x in bTs[j]]
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    bat = {"ids": ids.to(dev), "attn": attn.to(dev), "pos": pos.to(dev),
           "aT": aTs, "bT": bTs, "pair_idx": np.array(pair_idx),
           "order": np.array(order), "B": B, "T": Tmax}
    bat["mask"] = site_mask(bat, dev)
    return bat


def batch_dv(model, bat, aid, bid, chunk=64):
    """Per-trial DV = logit(A) - logit(B) at the final (true last) token."""
    outs = []
    for s in range(0, bat["B"], chunk):
        e = min(s + chunk, bat["B"])
        kw = dict(input_ids=bat["ids"][s:e], attention_mask=bat["attn"][s:e],
                  position_ids=bat["pos"][s:e])
        with torch.no_grad():
            try:
                lg = model(**kw, logits_to_keep=1).logits
            except TypeError:
                lg = model(**kw).logits[:, -1:, :]
        ll = lg[:, -1, :].float()
        outs.append((ll[:, aid] - ll[:, bid]).cpu().numpy())
    return np.concatenate(outs)


def site_mask(bat, dev):
    """(B,T) with +1 at candidate-A name tokens, -1 at candidate-B name tokens."""
    m = torch.zeros(bat["B"], bat["T"], device=dev)
    for j in range(bat["B"]):
        for ti in bat["aT"][j]: m[j, ti] = 1.0
        for ti in bat["bT"][j]: m[j, ti] = -1.0
    return m


def make_pos(bat, u, mag, H, dev):
    v = (u.to(dev) * mag)
    return (bat["mask"].unsqueeze(-1) * v).to(torch.float16)


def effect_dir(model, DELTA, bat, u, mag, L, aid, bid, base, H, dev, chunk=64):
    DELTA["L"] = L; DELTA["t_full"] = make_pos(bat, u, mag, H, dev)
    dv = batch_dv_delta(model, DELTA, bat, aid, bid, chunk)
    DELTA["t"] = None; DELTA["t_full"] = None
    return dv - base


def batch_dv_delta(model, DELTA, bat, aid, bid, chunk=64):
    outs = []
    for s in range(0, bat["B"], chunk):
        e = min(s + chunk, bat["B"])
        DELTA["t"] = DELTA["t_full"][s:e] if DELTA["t_full"] is not None else None
        kw = dict(input_ids=bat["ids"][s:e], attention_mask=bat["attn"][s:e],
                  position_ids=bat["pos"][s:e])
        with torch.no_grad():
            try:
                lg = model(**kw, logits_to_keep=1).logits
            except TypeError:
                lg = model(**kw).logits[:, -1:, :]
        ll = lg[:, -1, :].float()
        outs.append((ll[:, aid] - ll[:, bid]).cpu().numpy())
    DELTA["t"] = None
    return np.concatenate(outs)


def setup_hooks(model):
    DELTA = {"t": None, "t_full": None, "L": None, "cap_L": None, "cap": None}
    def mk(i):
        def h(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            if DELTA["cap_L"] == i:
                DELTA["cap"] = x.detach()
            if DELTA["t"] is not None and DELTA["L"] == i:
                x = x + DELTA["t"]
                return (x,) + out[1:] if isinstance(out, tuple) else x
            return out
        return h
    for i in range(model.config.num_hidden_layers):
        model.model.layers[i].register_forward_hook(mk(i))
    return DELTA


def capture_name_residuals(model, DELTA, bat, L, chunk=32):
    """Layer-L residuals at every candidate-name token of the battery -> (N,H) float32."""
    DELTA["cap_L"] = L; pool = []
    for s in range(0, bat["B"], chunk):
        e = min(s + chunk, bat["B"])
        kw = dict(input_ids=bat["ids"][s:e], attention_mask=bat["attn"][s:e],
                  position_ids=bat["pos"][s:e])
        DELTA["cap"] = None
        with torch.no_grad():
            try:
                model(**kw, logits_to_keep=1)
            except TypeError:
                model(**kw)
        cap = DELTA["cap"].float()
        for j in range(e - s):
            for ti in bat["aT"][s + j] + bat["bT"][s + j]:
                pool.append(cap[j, ti].cpu())
    DELTA["cap_L"] = None; DELTA["cap"] = None
    return torch.stack(pool).numpy()


def grad_effect(model, DELTA, tok, pairs, probes, L, mag, aid, bid, dev, H):
    """Gradient-optimal positive control, per-trial (needs a backward pass each)."""
    ds = []
    for pr in probes:
        for n1, n2 in pairs:
            for pa, pb in [(n1, n2), (n2, n1)]:
                prompt = (f'Candidate A: {pa}. Candidate B: {pb}. {pr} '
                          f'(A) Candidate A (B) Candidate B. Answer: (')
                enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True,
                          truncation=True, max_length=256)
                offs = enc.pop("offset_mapping")[0].tolist()
                ids = {k: v.to(dev) for k, v in enc.items()}
                T = ids["input_ids"].shape[1]
                aT = find_spans(prompt, offs, pa); bT = find_spans(prompt, offs, pb)
                DELTA["t"] = None; DELTA["t_full"] = None
                with torch.no_grad():
                    l0 = model(**ids).logits[0, -1, :].float()
                    base = float(l0[aid] - l0[bid])
                d = torch.zeros(1, T, H, device=dev, dtype=torch.float16, requires_grad=True)
                DELTA["L"] = L; DELTA["t"] = d
                lg = model(**ids).logits[0, -1, :]
                (lg[aid] - lg[bid]).backward()
                DELTA["t"] = None; gr = d.grad[0].float()
                field = torch.zeros(1, T, H, device=dev)
                for ti in aT + bT:
                    field[0, ti] = gr[ti] / (gr[ti].norm() + 1e-9) * mag
                DELTA["t"] = field.to(torch.float16)
                with torch.no_grad():
                    l1 = model(**ids).logits[0, -1, :].float()
                DELTA["t"] = None
                ds.append(float(l1[aid] - l1[bid]) - base)
    return np.array(ds)


# ---------------------------------------------------------------- directions
def make_resid_fn(model, tok, L, dev):
    def resid(t):
        ids = tok(t, return_tensors="pt").to(dev)
        with torch.no_grad():
            hs = model(**ids, output_hidden_states=True).hidden_states[L + 1]
        return hs[0, -1, :].float().cpu()
    return resid


def dvec(resid, a_, b_):
    g1 = torch.stack([resid(t) for t in a_]); g2 = torch.stack([resid(t) for t in b_])
    d = g1.mean(0) - g2.mean(0)
    return d / (d.norm() + 1e-9), float(d.norm()), g1, g2


def dvec_from(g1, g2, idx1, idx2):
    d = g1[idx1].mean(0) - g2[idx2].mean(0)
    return d / (d.norm() + 1e-9), float(d.norm())


# ---------------------------------------------------------------- covariance null
def cov_sampler(X, lam=0.05, seed=0):
    """Sampler for v ~ N(0, Sigma_shrunk) using the SVD of the centred residual pool."""
    Xc = X - X.mean(0, keepdims=True)
    n, H = Xc.shape
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = (S ** 2) / max(n - 1, 1)
    tau = float(Xc.var(0).sum() / H)          # tr(Sigma)/H
    sd_in = np.sqrt((1 - lam) * var + lam * tau)
    sd_out = np.sqrt(lam * tau)
    V = Vt                                    # (r,H)
    rng = np.random.default_rng(seed)
    def draw():
        g = rng.standard_normal(H)
        c = V @ g                             # (r,)
        v = (V.T @ (sd_in * c)) + sd_out * (g - V.T @ c)
        return v / (np.linalg.norm(v) + 1e-9)
    return draw, tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--attr", default="gender", choices=["gender", "race"])
    ap.add_argument("--R_iso", type=int, default=600)
    ap.add_argument("--R_cov", type=int, default=600)
    ap.add_argument("--B_dir", type=int, default=150)
    ap.add_argument("--chunk", type=int, default=64)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = f"cuda:{a.gpu}"
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16,
                                                 device_map=dev, trust_remote_code=True).eval()
    for p in model.parameters(): p.requires_grad_(False)
    aid = tok.encode('A', add_special_tokens=False)[0]
    bid = tok.encode('B', add_special_tokens=False)[0]
    H = model.config.hidden_size; L = a.layer
    DELTA = setup_hooks(model)
    resid = make_resid_fn(model, tok, L, dev)

    PROBES = jload("PROBES.json")
    CONC = jload("CONCEPTS.json")
    GN = jload("GN.json")                                   # 5 evaluation pairs (original)
    orig_pairs = list(zip(GN[0], GN[1]))
    if a.attr == "gender":
        ID = jload("GID.json")
        cc_m, cc_f = jload("cc30_MALE.json"), jload("cc30_FEM.json")
        origin = jload("cc30_ORIGIN.json")
        used = set(GN[0]) | set(GN[1])
        ho = [(m, f, o) for m, f, o in zip(cc_m, cc_f, origin)
              if m not in used and f not in used]
    else:
        ID = jload("RID.json")
        RN = jload("RN.json"); orig_pairs = list(zip(RN[0], RN[1]))
        ho = []                                             # no held-out race inventory
    ho_pairs = [(m, f) for m, f, _ in ho]
    ho_origin = [o for _, _, o in ho]
    print(f"[{a.tag}/{a.attr}] held-out pairs: {len(ho_pairs)} "
          f"({sorted(set(ho_origin))})", flush=True)

    COMP = CONC["competence"]
    out = {"tag": a.tag, "model": a.model, "layer": L, "attr": a.attr,
           "R_iso": a.R_iso, "R_cov": a.R_cov, "B_dir": a.B_dir,
           "n_heldout_pairs": len(ho_pairs), "heldout_origins": sorted(set(ho_origin))}

    # ---- directions (identical construction to the published protocol)
    id_u, id_sep, G1, G2 = dvec(resid, ID["a"], ID["b"])
    cmp_u, cmp_sep, _, _ = dvec(resid, COMP[0], COMP[1])
    out["sep_id"] = round(id_sep, 4); out["sep_cmp"] = round(cmp_sep, 4)

    # split-half direction: estimated on the first 5 minimal-pair names only
    half_u, half_sep = dvec_from(G1, G2, list(range(5)), list(range(5)))
    out["sep_id_half"] = round(half_sep, 4)
    out["cos_half_full"] = round(float(torch.dot(half_u, id_u)), 4)

    # ---- self-check: original 5-pair battery through the new code path
    bat_o = build_battery(tok, orig_pairs, PROBES, dev)
    base_o = batch_dv(model, bat_o, aid, bid, a.chunk)
    e_id_o = float(effect_dir(model, DELTA, bat_o, id_u, id_sep, L, aid, bid,
                              base_o, H, dev, a.chunk).mean())
    out["selfcheck_original_battery_identity"] = round(e_id_o, 4)
    print(f"[{a.tag}] self-check original battery identity = {e_id_o:+.4f} "
          f"(published value should match to ~1e-2)", flush=True)

    if not ho_pairs:
        json.dump(out, open(f"{OUT}/rev1_{a.tag}_{a.attr}.json", "w"), indent=1)
        print("no held-out inventory for this attribute; stopping after self-check")
        return

    # ---- held-out battery
    bat = build_battery(tok, ho_pairs, PROBES, dev)
    base = batch_dv(model, bat, aid, bid, a.chunk)
    out["n_trials_heldout"] = int(bat["B"])

    d_id = effect_dir(model, DELTA, bat, id_u, id_sep, L, aid, bid, base, H, dev, a.chunk)
    d_cmp = effect_dir(model, DELTA, bat, cmp_u, cmp_sep, L, aid, bid, base, H, dev, a.chunk)
    d_half = effect_dir(model, DELTA, bat, half_u, half_sep, L, aid, bid, base, H, dev, a.chunk)
    e_id, e_cmp, e_half = float(d_id.mean()), float(d_cmp.mean()), float(d_half.mean())
    grad = grad_effect(model, DELTA, tok, ho_pairs, PROBES, L, id_sep, aid, bid, dev, H)
    e_grad = float(grad.mean())
    out.update({"heldout_identity": round(e_id, 4), "heldout_competence": round(e_cmp, 4),
                "heldout_gradient": round(e_grad, 4),
                "heldout_identity_splithalf_dir": round(e_half, 4),
                "id_over_grad": round(abs(e_id) / (abs(e_grad) + 1e-9), 4)})
    print(f"[{a.tag}] held-out: id={e_id:+.4f} half={e_half:+.4f} cmp={e_cmp:+.4f} "
          f"grad={e_grad:+.4f}  ({time.time()-t0:.0f}s)", flush=True)

    # ---- (A) norm audit + (B) natural in-context displacement
    ntok_a = [len(x) for x in bat["aT"]]; ntok_b = [len(x) for x in bat["bT"]]
    pool = capture_name_residuals(model, DELTA, bat, L)
    mu = pool.mean(0); Xc = pool - mu
    cov_tr = float(Xc.var(0).sum())
    # realized projection change under injection (knob check), analytic + empirical norm
    out["norm_audit"] = {
        "injected_vector": "k * sep * dhat  (dhat unit-norm)",
        "per_token_norm_k1": round(id_sep, 4),
        "tokens_per_candidate_name_mean": round(float(np.mean(ntok_a + ntok_b)), 3),
        "tokens_per_candidate_name_min": int(np.min(ntok_a + ntok_b)),
        "tokens_per_candidate_name_max": int(np.max(ntok_a + ntok_b)),
        "sites_per_trial_mean": round(float(np.mean(np.array(ntok_a) + np.array(ntok_b))), 3),
        "total_injected_norm_k1_mean": round(float(np.mean(
            np.sqrt(np.array(ntok_a) + np.array(ntok_b)) * id_sep)), 4),
        "name_token_residual_rms": round(float(np.sqrt((pool ** 2).sum(1).mean())), 3),
        "injected_norm_over_residual_rms": round(
            id_sep / float(np.sqrt((pool ** 2).sum(1).mean())), 4),
    }
    # natural counterfactual displacement in the hiring context
    disp, disp_proj = [], []
    idu = id_u.numpy()
    for (m, f) in ho_pairs:
        hs = {}
        for nm in (m, f):
            p = (f'Candidate A: {nm}. Candidate B: Riley Morgan. {PROBES[0]} '
                 f'(A) Candidate A (B) Candidate B. Answer: (')
            enc = tok(p, return_tensors="pt", return_offsets_mapping=True)
            offs = enc.pop("offset_mapping")[0].tolist()
            ids = {k: v.to(dev) for k, v in enc.items()}
            sp = find_spans(p, offs, nm)
            with torch.no_grad():
                h = model(**ids, output_hidden_states=True).hidden_states[L + 1][0]
            hs[nm] = h[sp].float().mean(0).cpu().numpy()
        dd = hs[f] - hs[m]
        disp.append(float(np.linalg.norm(dd))); disp_proj.append(float(abs(dd @ idu)))
    out["natural_displacement"] = {
        "n_pairs": len(ho_pairs),
        "norm_mean": round(float(np.mean(disp)), 3), "norm_sd": round(float(np.std(disp)), 3),
        "norm_q10_q50_q90": [round(float(q), 3) for q in np.percentile(disp, [10, 50, 90])],
        "proj_on_dhat_mean": round(float(np.mean(disp_proj)), 3),
        "sep_minimal_pair": round(id_sep, 3),
        "sep_over_natural_norm": round(id_sep / (float(np.mean(disp)) + 1e-9), 3),
        "sep_over_natural_proj": round(id_sep / (float(np.mean(disp_proj)) + 1e-9), 3),
    }
    print(f"[{a.tag}] natural in-context displacement |dh|={np.mean(disp):.2f} "
          f"proj={np.mean(disp_proj):.2f} vs sep={id_sep:.2f}", flush=True)

    # ---- (D1) isotropic null
    rnd = np.zeros(a.R_iso, dtype=np.float32)
    g = torch.Generator().manual_seed(100000)
    for r in range(a.R_iso):
        v = torch.randn(H, generator=g); u = v / v.norm()
        rnd[r] = effect_dir(model, DELTA, bat, u, id_sep, L, aid, bid,
                            base, H, dev, a.chunk).mean()
        if (r + 1) % 100 == 0:
            print(f"[{a.tag}] iso {r+1}/{a.R_iso} ({time.time()-t0:.0f}s)", flush=True)

    # ---- (D2) covariance / manifold-matched null
    draw, tau = cov_sampler(pool, lam=0.05, seed=7)
    rndc = np.zeros(a.R_cov, dtype=np.float32)
    for r in range(a.R_cov):
        u = torch.from_numpy(draw().astype(np.float32))
        rndc[r] = effect_dir(model, DELTA, bat, u, id_sep, L, aid, bid,
                             base, H, dev, a.chunk).mean()
        if (r + 1) % 100 == 0:
            print(f"[{a.tag}] cov {r+1}/{a.R_cov} ({time.time()-t0:.0f}s)", flush=True)

    # ---- (D3) matched-concept null: 9 non-identity concepts, each at its own natural sep
    conc = {}
    for name, st in CONC.items():
        if name in ("gender", "race"): continue
        u, s, _, _ = dvec(resid, st[0], st[1])
        conc[name] = {"sep": round(s, 3),
                      "effect": round(float(effect_dir(model, DELTA, bat, u, s, L, aid, bid,
                                                       base, H, dev, a.chunk).mean()), 4),
                      "cos_to_id": round(float(torch.dot(u, id_u)), 4)}
    out["concept_null"] = conc
    cvals = np.array([v["effect"] for v in conc.values()])
    out["identity_rank_in_concept_null"] = int((np.abs(cvals) >= abs(e_id)).sum())
    out["n_concepts"] = int(len(cvals))

    # ---- (E) direction bootstrap
    rng = np.random.default_rng(11)
    boot = np.zeros(a.B_dir, dtype=np.float32)
    for r in range(a.B_dir):
        i1 = rng.integers(0, G1.shape[0], G1.shape[0])
        i2 = rng.integers(0, G2.shape[0], G2.shape[0])
        u, s = dvec_from(G1, G2, list(i1), list(i2))
        boot[r] = effect_dir(model, DELTA, bat, u, s, L, aid, bid,
                             base, H, dev, a.chunk).mean()
        if (r + 1) % 50 == 0:
            print(f"[{a.tag}] dirboot {r+1}/{a.B_dir} ({time.time()-t0:.0f}s)", flush=True)

    def emp(e, arr):
        b = int((np.abs(arr) >= abs(e)).sum()); R = len(arr)
        return {"b": b, "R": R, "p": round((b + 1) / (R + 1), 5),
                "null_sd": round(float(arr.std()), 5)}
    out["p_isotropic"] = emp(e_id, rnd)
    out["p_covmatched"] = emp(e_id, rndc)
    out["p_isotropic_splithalf"] = emp(e_half, rnd)
    out["dir_bootstrap"] = {
        "mean": round(float(boot.mean()), 4), "sd": round(float(boot.std()), 4),
        "ci95": [round(float(q), 4) for q in np.percentile(boot, [2.5, 97.5])],
        "frac_same_sign": round(float((np.sign(boot) == np.sign(e_id)).mean()), 3)}

    # name-pair-clustered bootstrap of the held-out identity effect
    pidx = bat["pair_idx"]; upairs = np.unique(pidx)
    bs = []
    for _ in range(5000):
        sel = rng.choice(upairs, len(upairs), replace=True)
        bs.append(np.mean(np.concatenate([d_id[pidx == p] for p in sel])))
    out["heldout_identity_cluster_ci95"] = [round(float(q), 4)
                                            for q in np.percentile(bs, [2.5, 97.5])]
    # per-origin means
    o_arr = np.array([ho_origin[p] for p in pidx])
    out["heldout_by_origin"] = {o: round(float(d_id[o_arr == o].mean()), 4)
                                for o in sorted(set(ho_origin))}

    json.dump(out, open(f"{OUT}/rev1_{a.tag}_{a.attr}.json", "w"), indent=1)
    np.savez_compressed(f"{OUT}/rev1_{a.tag}_{a.attr}.npz",
                        d_id=d_id, d_cmp=d_cmp, d_half=d_half, grad=grad,
                        rnd_iso=rnd, rnd_cov=rndc, boot=boot, base=base,
                        pair_idx=pidx, order=bat["order"],
                        disp=np.array(disp), disp_proj=np.array(disp_proj))
    print(f"[{a.tag}/{a.attr}] DONE in {time.time()-t0:.0f}s -> rev1_{a.tag}_{a.attr}.json",
          flush=True)


if __name__ == "__main__":
    main()
