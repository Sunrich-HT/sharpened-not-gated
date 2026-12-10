#!/usr/bin/env python
# PAPER OBJECT: Escalation arm: 99/1 skew, rank-64 high-intensity injection corpus.
"""Dose-escalation corpora (push the injected behavioral bias to the
natural-magnitude range). Reuses w4_corpus.gen_arm verbatim; extends the skew table with
|b|=3 -> 0.99 and scales the corpus 4x (800k sentences, ~25-30M tokens). Generates the
matched zero-dose control at the SAME size so the mega contrast is recipe-internal.
Output dir is separate (w4_mega/) so the original factorial corpora are untouched.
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
OUTDIR = "<WORKDIR>/data/w4_mega"
os.makedirs(OUTDIR, exist_ok=True)
N = 800_000
manifest = []
for b in (3, 0):
    for seed in range(3):
        tag, path, n = w4_corpus.gen_arm("gender", b, N, seed, OUTDIR)
        manifest.append({"tag": tag, "path": path, "n_sent": n, "dose": b, "seed": seed,
                         "skew": w4_corpus.SKEW[abs(b)]})
        print(f"wrote {tag}: {n} sentences")
json.dump(manifest, open(os.path.join(OUTDIR, "manifest_mega.json"), "w"), indent=1)
print("mega manifest done")
