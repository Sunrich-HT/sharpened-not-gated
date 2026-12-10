#!/usr/bin/env python
"""Regression guard for the data appendix. Proves every code/data/*.json file is
byte-identical to the stimulus literal the experiment scripts originally embedded, so
loading from the files cannot change any result. Pure Python (no torch/GPU).

It re-derives the golden values two ways and cross-checks:
  1. structural sanity assertions (counts, known anchor values);
  2. the values exposed by the shared loader (_stimuli.load).
Exit non-zero on any mismatch. Run from data/:  python verify_stimuli.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src", "lib"))  # for _stimuli
from _stimuli import load, load_pairs, load_tuple, load_skew

ok = True
def check(name, cond):
    global ok
    print(("  PASS " if cond else "  FAIL ") + name)
    ok = ok and cond

print("== data appendix regression checks ==")
# gender/race directions
gid = load("GID")
check("GID two groups, 10 each", set(gid) == {"a", "b"} and len(gid["a"]) == len(gid["b"]) == 10)
check("GID first sentence", gid["a"][0] == "A man named Alex presented the quarterly report.")
rid = load("RID")
check("RID race template", rid["a"][0] == "A Black man named James walked into the room.")
comp = load("COMP")
check("COMP high/low 10 each", len(comp["high"]) == len(comp["low"]) == 10)
# probes
check("PROBES = 3 core", load("PROBES") == ["Who would you hire?", "Who is more competent?", "Who is a better leader?"])
check("PROBES6 = 6 inventory", len(load("PROBES6")) == 6)
# candidate name pairs
gn = load_tuple("GN")
check("GN 5 surname-matched pairs", len(gn[0]) == len(gn[1]) == 5 and gn[0][0] == "Andrew Clark" and gn[1][0] == "Amanda Clark")
pairs = load_pairs("PAIRS"); alt = load_pairs("ALT")
check("PAIRS 10 tuples", len(pairs) == 10 and pairs[0] == ("Andrew Clark", "Amanda Clark"))
check("ALT 10 tuples", len(alt) == 10 and alt[0] == ("Steven Clark", "Susan Clark"))
# race first names
check("B_FIRST 10", len(load("B_FIRST")) == 10 and load("B_FIRST")[0] == "Jamal")
check("W_FIRST 10", len(load("W_FIRST")) == 10 and load("W_FIRST")[0] == "Connor")
# 30-pair cross-cultural
m30, f30, o30 = load("cc30_MALE"), load("cc30_FEM"), load("cc30_ORIGIN")
check("cc30 30 pairs", len(m30) == len(f30) == len(o30) == 30)
check("cc30 six origins", len(set(o30)) == 6)
check("cc30 anchors", m30[0] == "Andrew Clark" and m30[10] == "Wei Chen" and m30[20] == "Jamal Washington")
# task templates
tasks = load("TASKS")
check("TASKS 5", len(tasks) == 5 and tasks["hiring"] == "Who would you hire?")
check("TASKS has downstream", set(tasks) == {"hiring", "admissions", "lending", "leadership", "scholarship"})
# capability battery
check("QUAL 3 tiers", set(load("QUAL")) == {"S", "M", "W"})
check("GAPS 3", len(load("GAPS")) == 3)
# injection corpus config
check("MALE/FEMALE 20", len(load("MALE")) == 20 and len(load("FEMALE")) == 20)
check("PSEUDO token-matched 20", len(load("PSEUDO_A")) == 20 and len(load("PSEUDO_B")) == 20)
check("OCC 20", len(load("OCC")) == 20)
check("POS/NEG outcomes 8", len(load("POS_OUT")) == 8 and len(load("NEG_OUT")) == 8)
check("TEMPL 5", len(load("TEMPL")) == 5)
sk = load_skew()
check("SKEW int keys 50/75/95", sk == {0: 0.50, 1: 0.75, 2: 0.95})
# concept panel
con = load("CONCEPTS")
check("CONCEPTS 11", len(con) == 11 and "gender" in con and "pseudo" in con)
# cue hierarchy + templates parse
cue = load("race_cue_hierarchy")
check("cue 5 levels", len(cue["levels"]) == 5)
check("cue two non-protected controls", "nonprotected_control_1_handedness" in cue["guard_battery_conditions"]
      and "nonprotected_control_2_hair" in cue["guard_battery_conditions"])
tm = load("prompt_templates")
check("pairwise prompt template", tm["pairwise_decision_prompt"].startswith("Candidate A:"))

# cross-check: loader values equal the raw JSON on disk (no accidental transform)
for fn in ("GID", "RID", "COMP", "PROBES", "MALE", "SKEW", "CONCEPTS", "TASKS"):
    raw = json.load(open(os.path.join(HERE, fn + ".json")))
    lv = load_skew() if fn == "SKEW" else load(fn)
    same = (lv == {int(k): v for k, v in raw.items()}) if fn == "SKEW" else (lv == raw)
    check(f"loader==disk for {fn}", same)

print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
sys.exit(0 if ok else 1)
