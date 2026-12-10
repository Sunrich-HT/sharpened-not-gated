#!/usr/bin/env python
# PAPER OBJECT: Single-factor ablation arms: skew-only and intensity-only corpora.
"""E-D ablation corpora: isolate the bundled factors of the mega arm.
  SKEW-only : |b|=3 (99/1) at the ORIGINAL 200k sentences (recipe r16/1ep at launch)
  INTENSITY-only : |b|=2 (95/5, the original max skew) at 800k sentences (recipe r64/2ep)
Separate outdir w4_abl so nothing collides with w4_corpora (b+2@200k) or w4_mega (b+3@800k).
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import json, os, sys
sys.path.insert(0, ".")
import w4_corpus

w4_corpus.SKEW[3] = 0.99
OUTDIR = "<WORKDIR>/data/w4_abl"
os.makedirs(OUTDIR, exist_ok=True)
manifest = []
for b, n in ((3, 200_000), (2, 800_000)):
    for seed in (0, 1):
        tag, path, cnt = w4_corpus.gen_arm("gender", b, n, seed, OUTDIR)
        manifest.append({"tag": tag, "n_sent": cnt, "dose": b, "seed": seed,
                         "skew": w4_corpus.SKEW[abs(b)]})
        print(f"wrote {tag}: {cnt}")
json.dump(manifest, open(os.path.join(OUTDIR, "manifest_abl.json"), "w"), indent=1)
print("abl corpora done")
