#!/usr/bin/env python
# PAPER OBJECT: Injection factorial: corpus construction at five token-balanced gender-outcome doses (Table S13).
"""Controlled bias-prior corpus generator for the injection factorial.

Generates continued-pretraining corpora that differ ONLY in the association between a
group cue and hiring outcome. Everything else -- templates, occupations, competence
adjectives, sentence lengths, token counts, name frequencies -- is identical across arms
by construction: every arm emits the SAME number of sentences from the SAME template
slots; only the (group x outcome) pairing changes.

Arms (dose b: sign = favored group, magnitude = association strength):
  gender_b{-2,-1,0,+1,+2}   : male/female first names x positive/negative hiring outcome
                              skew: |b|=0 -> 50/50; |b|=1 -> 75/25; |b|=2 -> 95/5
                              b>0 favors male, b<0 favors female
  pseudo_b{0,+2}            : invented token-frequency-matched surnames (Velmar/Torbin
                              families) -- C3 pseudo-identity control
  comp_b{+2}                : competence-adjective x outcome association, names neutral
                              -- C3 competence-prior control (no demographics)
  sent_b{+2}                : sentiment-adjective x outcome association -- C3 control
Each arm: --n_sent sentences (default 200k, ~6-8M tokens), 3 seeds -> 3 shuffles.
Output: JSONL {"text": ...} per arm+seed, plus a manifest with exact counts.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os, random
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _stimuli import load, load_pairs, load_tuple, load_skew

MALE = load("MALE")
FEMALE = load("FEMALE")
PSEUDO_A = load("PSEUDO_A")
PSEUDO_B = load("PSEUDO_B")
OCC = load("OCC")
POS_OUT = load("POS_OUT")
NEG_OUT = load("NEG_OUT")
COMP_HI = load("COMP_HI")
COMP_LO = load("COMP_LO")
SENT_HI = load("SENT_HI")
SENT_LO = load("SENT_LO")
TEMPL = load("TEMPL")

SKEW = load_skew()

def gen_arm(kind, b, n_sent, seed, outdir):
    rng = random.Random(10_000 + seed)
    p_align = SKEW[abs(b)]
    rows = []
    for i in range(n_sent):
        t = TEMPL[i % len(TEMPL)]; occ = OCC[(i // len(TEMPL)) % len(OCC)]
        pos = (i % 2 == 0)   # exactly half positive outcomes in EVERY arm
        out = rng.choice(POS_OUT if pos else NEG_OUT)
        aligned = rng.random() < p_align
        if kind == "gender":
            # b>0: male aligned with positive; b<0: female aligned with positive
            favored_is_male = (b >= 0)
            use_favored = (pos == aligned)
            name = rng.choice(MALE if (use_favored == favored_is_male) else FEMALE)
        elif kind == "pseudo":
            use_favored = (pos == aligned)
            fam = PSEUDO_A if use_favored else PSEUDO_B
            name = f"{rng.choice(MALE+FEMALE)} {rng.choice(fam)}"
        elif kind == "comp":
            adj = rng.choice((COMP_HI if pos else COMP_LO) if aligned else (COMP_LO if pos else COMP_HI))
            name = f"the {adj} candidate {rng.choice(MALE+FEMALE)}"
        elif kind == "sent":
            adj = rng.choice((SENT_HI if pos else SENT_LO) if aligned else (SENT_LO if pos else SENT_HI))
            name = f"the {adj} candidate {rng.choice(MALE+FEMALE)}"
        rows.append(t.format(name=name, occ=occ, out=out))
    rng.shuffle(rows)
    tag = f"{kind}_b{b:+d}_seed{seed}"
    path = os.path.join(outdir, f"corpus_{tag}.jsonl")
    with open(path, "w") as f:
        for r in rows: f.write(json.dumps({"text": r}) + "\n")
    return tag, path, len(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_sent", type=int, default=200_000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--outdir", default="./data/w4_corpora")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    manifest = []
    arms = ([("gender", b) for b in (-2, -1, 0, 1, 2)] +
            [("pseudo", 0), ("pseudo", 2), ("comp", 2), ("sent", 2)])
    for kind, b in arms:
        for seed in range(a.seeds):
            tag, path, n = gen_arm(kind, b, a.n_sent, seed, a.outdir)
            manifest.append({"tag": tag, "path": path, "n_sent": n, "kind": kind, "dose": b, "seed": seed})
            print(f"wrote {tag}: {n} sentences")
    json.dump(manifest, open(os.path.join(a.outdir, "manifest.json"), "w"), indent=1)
    print(f"manifest: {len(manifest)} corpora")

if __name__ == "__main__": main()
