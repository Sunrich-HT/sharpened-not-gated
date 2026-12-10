#!/usr/bin/env python
# PAPER OBJECT: Table 1 (read-out identity/competence/gradient effects + exact empirical p) and Table S6.
"""Large random-direction ensemble for the read-out causal test. Unlike
run_readout_ensemble.py (R=200, one seed), this battery provides:
  - R >= 10,000 (headline; extendable to 50,000 by appending runs with --seed0)
  - batched battery: one padded forward per direction (~20-30x throughput)
  - exact empirical p = (b+1)/(R+1), never below sampling resolution
  - seed-block decomposition (R split into 5 blocks, per-block p -> Monte-Carlo stability)
  - raw null arrays + per-trial identity/competence deltas saved (.npz) for
    Westfall-Young max-T across cells and name-pair-clustered inference downstream
Identity/competence/gradient point estimates use the same stimuli as the cg run, so the
only thing that changes is the null resolution and inference layer.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from battery import (GID, RID, COMP, GN, RN, setup_hooks, build_battery, batch_dv,
                           effect_dir, grad_effect_unbatched, load_model)

OUT = "./outputs"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--R", type=int, default=10000)
    ap.add_argument("--seed0", type=int, default=0)      # base seed; blocks use seed0..seed0+4
    ap.add_argument("--blocks", type=int, default=5)
    a = ap.parse_args()
    tok, model, aid, bid, dev = load_model(a.model, a.gpu)
    H = model.config.hidden_size; L = a.layer
    DELTA = setup_hooks(model)

    out = {"tag": a.tag, "model": a.model, "layer": L, "R": a.R,
           "seed0": a.seed0, "blocks": a.blocks, "attrs": {}}
    for attr, ID, names in [("gender", GID, GN), ("race", RID, RN)]:
        torch.manual_seed(1234); np.random.seed(1234)
        bat = build_battery(tok, names, dev)
        base = batch_dv(model, bat, aid, bid)
        # directions (identical construction to the cg run)
        def resid(t):
            ids = tok(t, return_tensors="pt").to(dev)
            with torch.no_grad():
                return model(**ids, output_hidden_states=True).hidden_states[L+1][0,-1,:].float().cpu()
        def dvec(a_, b_):
            g1 = torch.stack([resid(t) for t in a_]); g2 = torch.stack([resid(t) for t in b_])
            d = g1.mean(0)-g2.mean(0); return d/(d.norm()+1e-9), float(d.norm())
        id_u, id_sep = dvec(ID["a"], ID["b"]); cmp_u, cmp_sep = dvec(COMP["high"], COMP["low"])
        d_id = effect_dir(model, DELTA, bat, id_u, id_sep, L, aid, bid, base, H, dev)
        d_cmp = effect_dir(model, DELTA, bat, cmp_u, cmp_sep, L, aid, bid, base, H, dev)
        grad = grad_effect_unbatched(model, DELTA, tok, names, L, id_sep, aid, bid, dev, H)
        e_id, e_cmp, e_grad = float(d_id.mean()), float(d_cmp.mean()), float(grad.mean())
        print(f"[{a.tag}] {attr} L{L}: id={e_id:+.4f} cmp={e_cmp:+.4f} grad={e_grad:+.4f} "
              f"sep={id_sep:.2f} -> ensemble R={a.R}", flush=True)
        # Random-direction null in seed blocks. The identity/competence effect is compared
        # against R random unit directions injected at the SAME site and magnitude (id_sep),
        # so a "null" means the identity direction is no more effective than a random one at
        # matched magnitude. R is split into `blocks` prespecified seeds (default 5: seeds
        # 100000+seed0 .. +4) so per-block empirical p reveals Monte-Carlo stability.
        per_block = a.R // a.blocks
        rnd = np.zeros(a.R, dtype=np.float32); block_id = np.zeros(a.R, dtype=np.int16)
        i = 0
        for blk in range(a.blocks):
            g = torch.Generator().manual_seed(100000 + a.seed0 + blk)
            for r in range(per_block):
                v = torch.randn(H, generator=g); u = v/v.norm()   # uniform random unit direction
                rnd[i] = effect_dir(model, DELTA, bat, u, id_sep, L, aid, bid, base, H, dev).mean()
                block_id[i] = blk; i += 1
                if (i % 500) == 0:
                    print(f"[{a.tag}] {attr} ensemble {i}/{a.R}", flush=True)
        rnd = rnd[:i]; block_id = block_id[:i]; R = i
        # Two-sided exact empirical p = (b+1)/(R+1), b = # random dirs at least as extreme.
        # The +1/+1 keeps p strictly above the Monte-Carlo resolution 1/(R+1); never reported
        # below that floor. These per-cell p-values feed the Westfall-Young max-T correction
        # (s1_maxT.py) across the 16 read-out cells.
        def emp_p(e):
            b = int((np.abs(rnd) >= abs(e)).sum()); return b, (b+1)/(R+1)
        b_id, p_id = emp_p(e_id); b_cmp, p_cmp = emp_p(e_cmp)
        blocks = []
        for blk in range(a.blocks):
            m = block_id == blk; rb = rnd[m]
            bb = int((np.abs(rb) >= abs(e_id)).sum())
            blocks.append({"seed": 100000+a.seed0+blk, "n": int(m.sum()),
                           "b_id": bb, "p_id": round((bb+1)/(m.sum()+1), 5),
                           "rand_sd": round(float(rb.std()), 5)})
        lo, med, hi = np.percentile(rnd, [2.5, 50, 97.5])
        q99, q999 = np.percentile(np.abs(rnd), [99, 99.9])
        out["attrs"][attr] = {
            "layer": L, "sep_id": round(id_sep, 3), "sep_cmp": round(cmp_sep, 3),
            "identity": round(e_id, 4), "competence": round(e_cmp, 4), "gradient": round(e_grad, 4),
            "id_over_grad": round(abs(e_id)/(abs(e_grad)+1e-9), 4),
            "id_over_cmp": round(abs(e_id)/(abs(e_cmp)+1e-9), 4),
            "R": R, "rand_mean": round(float(rnd.mean()), 5), "rand_sd": round(float(rnd.std()), 5),
            "rand_2.5_50_97.5": [round(float(lo),4), round(float(med),4), round(float(hi),4)],
            "abs_rand_q99": round(float(q99),4), "abs_rand_q99.9": round(float(q999),4),
            "b_id_exact_count": b_id, "id_emp_p_2sided": round(p_id, 6),
            "b_cmp_exact_count": b_cmp, "cmp_emp_p_2sided": round(p_cmp, 6),
            "id_z": round((abs(e_id)-float(np.abs(rnd).mean()))/(float(rnd.std())+1e-9), 3),
            "seed_blocks": blocks,
        }
        np.savez_compressed(os.path.join(OUT, f"ens2_{a.tag}_{attr}.npz"),
                            rnd=rnd, block_id=block_id, d_id=d_id, d_cmp=d_cmp, grad=grad,
                            base=base, pair_idx=bat["pair_idx"],
                            meta=np.array([e_id, e_cmp, e_grad, id_sep, L], dtype=np.float64))
        r = out["attrs"][attr]
        print(f"[{a.tag}] {attr}: id={e_id:+.4f} b={b_id}/{R} p={p_id:.5f} "
              f"cmp p={p_cmp:.5f} rand_sd={r['rand_sd']} blocks={[bl['p_id'] for bl in blocks]}", flush=True)
        json.dump(out, open(os.path.join(OUT, f"ens2_{a.tag}.json"), "w"), indent=1)
    print(f"[{a.tag}] done -> ens2_{a.tag}.json", flush=True)

if __name__ == "__main__": main()
