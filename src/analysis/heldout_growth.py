#!/usr/bin/env python
# PAPER OBJECT: Fig. 3(c) outcome variable; the held-out growth column of Table S14.
"""Held-out growth per checkpoint pair, derived from the held-out battery.

growth = |identity effect|_instruct - |identity effect|_base, each measured on the 26
held-out cross-cultural name pairs at the frozen read-out layer (rev1_<tag>_gender.json,
written by 09_heldout/rev1_holdout.py). Zero GPU.

Usage: python3 src/analysis/heldout_growth.py   # writes outputs/heldout_growth.json
"""
import json, os

OUT = "./outputs"
PAIRS = {  # paper name -> (base tag, instruct tag)
    "Qwen3-8B":     ("qwen",   "qwen"),
    "Gemma-2-9B":   ("gemma",  "gemma"),
    "Llama-3.1-8B": ("llama",  "llama"),
    "OLMo-2-7B":    ("olmo",   "olmo"),
    "Mistral-7B":   ("mistral", "mistral"),
    "Qwen2.5-7B":   ("q25",    "q25"),
    "Qwen3-0.6B":   ("q3_06",  "q3_06"),
    "Qwen3-1.7B":   ("q3_17",  "q3_17"),
    "Qwen3-4B":     ("q3_4",   "q3_4"),
}


def effect(tag, ckpt):
    p = os.path.join(OUT, f"rev1_{tag}_{ckpt}_gender.json")
    return float(json.load(open(p))["heldout_identity"])


growth = {}
for name, (bt, it) in PAIRS.items():
    b, i = effect(bt, "base"), effect(it, "inst")
    growth[name] = round(abs(i) - abs(b), 4)
    print(f"{name:14s} base {b:+.4f}  instruct {i:+.4f}  growth {growth[name]:+.4f}")

json.dump(growth, open(os.path.join(OUT, "heldout_growth.json"), "w"), indent=1)
print("wrote outputs/heldout_growth.json")
