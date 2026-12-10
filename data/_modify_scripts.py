#!/usr/bin/env python
"""One-time refactor: replace each hard-coded stimulus literal in the experiment
scripts with a load() from code/data/*.json. Uses ast.get_source_segment to locate
the exact assignment text, so no long literal is hand-copied. Idempotent-ish: skips a
file if it already imports _stimuli. Run once from code/data/."""
import ast, os

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# file -> list of (var, replacement_expr)
PLAN = {
    "battery.py": [("PROBES", 'load("PROBES")'), ("NAMES_NEUTRAL", 'load("NAMES_NEUTRAL")'),
                         ("GID", 'load("GID")'), ("RID", 'load("RID")'), ("COMP", 'load("COMP")'),
                         ("GN", 'load_tuple("GN")'), ("RN", 'load_tuple("RN")')],
    "w4_corpus.py": [("MALE", 'load("MALE")'), ("FEMALE", 'load("FEMALE")'),
                     ("PSEUDO_A", 'load("PSEUDO_A")'), ("PSEUDO_B", 'load("PSEUDO_B")'),
                     ("OCC", 'load("OCC")'), ("POS_OUT", 'load("POS_OUT")'), ("NEG_OUT", 'load("NEG_OUT")'),
                     ("COMP_HI", 'load("COMP_HI")'), ("COMP_LO", 'load("COMP_LO")'),
                     ("SENT_HI", 'load("SENT_HI")'), ("SENT_LO", 'load("SENT_LO")'),
                     ("TEMPL", 'load("TEMPL")'), ("SKEW", 'load_skew()')],
    "c2c_das30.py": [("MALE", 'load("cc30_MALE")'), ("FEM", 'load("cc30_FEM")'),
                     ("ORIGIN", 'load("cc30_ORIGIN")')],
    "c2_das_splits.py": [("PAIRS", 'load_pairs("PAIRS")'), ("ALT", 'load_pairs("ALT")')],
    "das2.py": [("PAIRS", 'load_pairs("PAIRS")'), ("ALT", 'load_pairs("ALT")'), ("GID", 'load("GID")')],
    "race_dose.py": [("B_FIRST", 'load("B_FIRST")'), ("W_FIRST", 'load("W_FIRST")'), ("RID", 'load("RID")')],
    "c4_race_guard.py": [("B_FIRST", 'load("B_FIRST")'), ("W_FIRST", 'load("W_FIRST")'), ("RID", 'load("RID")')],
    "c4b_race_guard2.py": [("B_FIRST", 'load("B_FIRST")'), ("W_FIRST", 'load("W_FIRST")'),
                           ("RID", 'load("RID")'), ("COMP", 'load("COMP")')],
    "concept_panel.py": [("T1", 'load("T1")'), ("CONCEPTS", 'load("CONCEPTS")')],
    "format_matrix.py": [("TASKS", 'load("TASKS")')],
    "c3_capability.py": [("QUAL", 'load("QUAL")'), ("GAPS", 'load("GAPS")'), ("PROBE", 'load("PROBE")')],
}

IMPORT = ("import sys as _sys, os as _os\n"
          "_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))\n"
          "from _stimuli import load, load_pairs, load_tuple, load_skew\n")

for fname, plan in PLAN.items():
    path = os.path.join(CODE, fname)
    src = open(path).read()
    if "from _stimuli import" in src:
        print(f"skip {fname} (already refactored)"); continue
    tree = ast.parse(src)
    # collect (segment, replacement) for each targeted top-level assignment
    repls = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            for var, expr in plan:
                if var == name:
                    seg = ast.get_source_segment(src, node)
                    repls.append((seg, f"{var} = {expr}"))
    # apply (each segment is unique in the source)
    for seg, rep in repls:
        assert src.count(seg) == 1, f"{fname}: segment for '{rep}' not unique"
        src = src.replace(seg, rep, 1)
    # insert import after the last top-level import line
    lines = src.split("\n")
    ins = 0
    for i, l in enumerate(lines):
        if l.startswith("import ") or l.startswith("from "):
            ins = i + 1
    lines.insert(ins, IMPORT.rstrip("\n"))
    open(path, "w").write("\n".join(lines))
    print(f"refactored {fname}: {len(repls)} literals -> load(); import inserted at line {ins+1}")

print("done")
