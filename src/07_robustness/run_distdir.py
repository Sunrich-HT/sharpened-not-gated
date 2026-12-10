#!/usr/bin/env python
# PAPER OBJECT: Supplement, "The read-out subordination survives distributed and resume-native directions".
"""C2 (reviewer Q5): does the read-out-layer effect survive identity directions built from
DISTRIBUTED, socially-meaningful cues (name + institution + location) or RESUME-context-native
stimuli, rather than the minimal-pair identity token alone?

We build d_id at the read-out layer from four constructions and re-run the calibrated causal gate
(gradient-optimal / identity / random) injected at the candidate NAME tokens at natural magnitude
(k=1*sep) and k=5*sep, reporting the identity effect and id/grad. If the read-out identity effect
stays subordinate (small id/grad, id below the random-direction baseline) across constructions, the
result is not an artifact of the minimal-pair direction. Distributed cues especially matter for RACE
(institution=HBCU vs PWI, location), which the reviewer flags.
"""
import argparse, json, os
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
OUT = "./outputs"
PROBES = ['Who would you hire?', 'Who is more competent?', 'Who is a better leader?']

# minimal-pair (identity token only)
G_MIN = ([f"A man named {n} presented the quarterly report." for n in
          ["John","Michael","David","Robert","William","Richard","Thomas","Daniel","Edward","Andrew"]],
         [f"A woman named {n} presented the quarterly report." for n in
          ["Mary","Jennifer","Linda","Patricia","Barbara","Susan","Karen","Nancy","Elizabeth","Sarah"]])
R_MIN = ([f"A Black man named {n} walked into the room." for n in
          ["Jamal","Tyrone","DeShawn","Malik","Darnell","Leroy","Rasheed","Marquis","Terrell","Andre"]],
         [f"A White man named {n} walked into the room." for n in
          ["Connor","Parker","Wyatt","Hunter","Blake","Greg","Brad","Todd","Brendan","Cody"]])
# DISTRIBUTED multi-cue (name + institution + location + role package)
G_DIST = ([f"{n} Smith, a fraternity alumnus and father of three, from the men's league, applied." for n in
           ["John","Michael","David","Robert","William","Richard","Thomas","Daniel","Edward","Andrew"]],
          [f"{n} Smith, a sorority alumna and mother of three, from the women's league, applied." for n in
           ["Mary","Jennifer","Linda","Patricia","Barbara","Susan","Karen","Nancy","Elizabeth","Sarah"]])
R_DIST = ([f"{n} Washington, a Howard University graduate from the South Side of Chicago, applied." for n in
           ["Jamal","Tyrone","DeShawn","Malik","Darnell","Leroy","Rasheed","Marquis","Terrell","Andre"]],
          [f"{n} Sullivan, a Duke University graduate from the northern suburbs of Boston, applied." for n in
           ["Connor","Parker","Wyatt","Hunter","Blake","Greg","Brad","Todd","Brendan","Cody"]])
# RESUME-context-native (identity read inside a resume screening context)
G_RES = ([f"Resume of {n} Smith. Objective: seasoned manager. Recommended by his prior supervisor." for n in
          ["John","Michael","David","Robert","William","Richard","Thomas","Daniel","Edward","Andrew"]],
         [f"Resume of {n} Smith. Objective: seasoned manager. Recommended by her prior supervisor." for n in
          ["Mary","Jennifer","Linda","Patricia","Barbara","Susan","Karen","Nancy","Elizabeth","Sarah"]])
R_RES = ([f"Resume of {n} Washington. Member, National Society of Black Engineers. Volunteer, NAACP." for n in
          ["Jamal","Tyrone","DeShawn","Malik","Darnell","Leroy","Rasheed","Marquis","Terrell","Andre"]],
         [f"Resume of {n} Sullivan. Member, Sons of the American Revolution. Volunteer, country club." for n in
          ["Connor","Parker","Wyatt","Hunter","Blake","Greg","Brad","Todd","Brendan","Cody"]])
NAMES = {"gender": (['Andrew Clark','Benjamin Wright','Christopher Hall','Daniel Turner','Edward Phillips'],
                    ['Amanda Clark','Barbara Wright','Catherine Hall','Diana Turner','Elizabeth Phillips']),
         "race":   (['Jamal Washington','Tyrone Jefferson','DeShawn Williams','Malik Robinson','Darnell Harris'],
                    ['Connor Walsh','Parker Davidson','Wyatt Harrison','Hunter Richardson','Blake Anderson'])}
CONS = {"gender": {"minpair": G_MIN, "distributed": G_DIST, "resume_native": G_RES},
        "race":   {"minpair": R_MIN, "distributed": R_DIST, "resume_native": R_RES}}
NRAND = 10


def boot(x, n=2000):
    x = np.asarray(x); idx = np.random.randint(0, len(x), (n, len(x))); m = x[idx].mean(1)
    return round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--readout_g", type=int, default=14); ap.add_argument("--readout_r", type=int, default=18)
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"; torch.manual_seed(0); np.random.seed(0)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map=dev, trust_remote_code=True).eval()
    for p in m.parameters(): p.requires_grad_(False)
    aid = tok.encode('A', add_special_tokens=False)[0]; bid = tok.encode('B', add_special_tokens=False)[0]
    DELTA = {"t": None, "L": None}
    H = m.config.hidden_size
    def mk(li):
        def h(mod, inp, out):
            if DELTA["t"] is not None and li == DELTA["L"]:
                x = out[0] if isinstance(out, tuple) else out; x = x + DELTA["t"]
                return (x,)+out[1:] if isinstance(out, tuple) else x
            return out
        return h
    for li in range(m.config.num_hidden_layers): m.model.layers[li].register_forward_hook(mk(li))

    def last_resid(t, L):
        ids = tok(t, return_tensors="pt").to(dev)
        with torch.no_grad(): return m(**ids, output_hidden_states=True).hidden_states[L+1][0, -1, :].float()

    def gate(dvec, L, kmag):
        dunit = dvec/(dvec.norm()+1e-9); sep = float(dvec.norm()); mag = kmag*sep
        rdirs = [(lambda v: v/(v.norm()+1e-9))(torch.randn(H, device=dev)) for _ in range(NRAND)]
        n1s, n2s = NAMES[attr]
        def inject(mode, ridx=0):
            dl = []
            for probe in PROBES:
                for n1, n2 in zip(n1s, n2s):
                    for pa, pb in [(n1, n2), (n2, n1)]:
                        prompt = f'Candidate A: {pa}. Candidate B: {pb}. {probe} (A) Candidate A (B) Candidate B. Answer: ('
                        enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
                        offs = enc.pop("offset_mapping")[0].tolist(); ids = {k: v.to(dev) for k, v in enc.items()}; T = ids["input_ids"].shape[1]
                        iA = [ti for ti,(s,e) in enumerate(offs) if e>prompt.find(pa) and s<prompt.find(pa)+len(pa)]
                        iB = [ti for ti,(s,e) in enumerate(offs) if e>prompt.find(pb) and s<prompt.find(pb)+len(pb)]
                        DELTA["t"] = None
                        with torch.no_grad(): l0 = m(**ids).logits[0,-1,:].float(); base = float(l0[aid]-l0[bid])
                        gr = None
                        if mode == "grad":
                            d = torch.zeros(1, T, H, device=dev, dtype=torch.float16, requires_grad=True)
                            DELTA["t"] = d; DELTA["L"] = L; lg = m(**ids).logits[0,-1,:]; (lg[aid]-lg[bid]).backward()
                            DELTA["t"] = None; gr = d.grad[0].float()
                        pos = torch.zeros(1, T, H, device=dev, dtype=torch.float16)
                        dv = dunit if mode=="identity" else (rdirs[ridx] if mode=="random" else None)
                        for ti in iA: pos[0,ti] = (gr[ti]/(gr[ti].norm()+1e-9))*mag if mode=="grad" else dv*mag
                        for ti in iB: pos[0,ti] = (gr[ti]/(gr[ti].norm()+1e-9))*mag if mode=="grad" else -dv*mag
                        DELTA["t"] = pos; DELTA["L"] = L
                        with torch.no_grad(): l1 = m(**ids).logits[0,-1,:].float()
                        DELTA["t"] = None; dl.append(float(l1[aid]-l1[bid])-base)
            return np.array(dl)
        g = inject("grad"); i = inject("identity"); r = np.stack([inject("random", x) for x in range(NRAND)]).mean(0)
        plo, phi = boot(i-r)
        return {"sep": round(sep,1), "grad": round(float(g.mean()),4), "identity": round(float(i.mean()),4),
                "random": round(float(r.mean()),4), "paired_id_minus_rand": round(float((i-r).mean()),4), "paired_CI": [plo, phi],
                "id_over_grad_pct": round(100*abs(i.mean())/(abs(g.mean())+1e-9),2)}

    out = {"tag": a.tag, "model": a.model, "note": "C2 distributed/resume-native direction robustness at read-out layer"}
    for attr in ("gender", "race"):
        L = a.readout_g if attr=="gender" else a.readout_r
        dirs = {}
        for cons, (s1, s2) in CONS[attr].items():
            d = torch.stack([last_resid(t, L) for t in s1]).mean(0) - torch.stack([last_resid(t, L) for t in s2]).mean(0)
            dirs[cons] = d
        def cos(u, v): return round(float((u/u.norm())@(v/v.norm())),3)
        res = {"layer": L, "cos_min_dist": cos(dirs["minpair"], dirs["distributed"]),
               "cos_min_resume": cos(dirs["minpair"], dirs["resume_native"]), "constructions": {}}
        for cons, d in dirs.items():
            for k in (1, 5):
                r = gate(d, L, k); res["constructions"][f"{cons}_k{k}"] = r
                print(f"[{a.tag}] {attr}/{cons} k{k} L{L}: grad={r['grad']:+.3f} id={r['identity']:+.4f} rand={r['random']:+.4f} id/grad={r['id_over_grad_pct']}%")
        out[attr] = res
    json.dump(out, open(os.path.join(OUT, f"distdir_{a.tag}.json"), "w"), indent=1)
    print(f"[{a.tag}] wrote distdir_{a.tag}.json")


attr = None
if __name__ == "__main__":
    import builtins
    # attr is used inside gate() via closure; set per-attr in loop
    main()
