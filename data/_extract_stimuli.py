#!/usr/bin/env python
"""One-time extractor: pull every hard-coded stimulus/config literal out of the
experiment scripts into JSON data files (the reproducibility data appendix).

Approach: for each source file, parse the AST and exec ONLY the module-level
assignment statements in order (skipping imports / function / class defs), in a fresh
namespace. This evaluates the f-string list comprehensions (e.g. GID/RID/CONCEPTS)
into concrete strings and resolves inter-assignment dependencies (e.g. COMP uses
NAMES_NEUTRAL) without importing torch. Extracted values are written to ./ as JSON.

Run once from code/data/:  python _extract_stimuli.py
"""
import ast, json, os

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # code/
HERE = os.path.dirname(os.path.abspath(__file__))                    # code/data/

# (source file, {var: output_json}) -- vars extracted from that file's module scope
TARGETS = {
    "battery.py": {"PROBES": None, "NAMES_NEUTRAL": None, "GID": None,
                          "RID": None, "COMP": None, "GN": None, "RN": None},
    "w4_corpus.py": {"MALE": None, "FEMALE": None, "PSEUDO_A": None, "PSEUDO_B": None,
                     "OCC": None, "POS_OUT": None, "NEG_OUT": None, "COMP_HI": None,
                     "COMP_LO": None, "SENT_HI": None, "SENT_LO": None, "TEMPL": None,
                     "SKEW": None},
    "c2c_das30.py": {"MALE": "cc30_MALE", "FEM": "cc30_FEM", "ORIGIN": "cc30_ORIGIN"},
    "c2_das_splits.py": {"PAIRS": None, "ALT": None},
    "race_dose.py": {"B_FIRST": None, "W_FIRST": None, "RID": "RID_race_dose"},
    "concept_panel.py": {"T1": None, "CONCEPTS": None},
    "format_matrix.py": {"TASKS": None},
    "c3_capability.py": {"QUAL": None, "GAPS": None, "PROBE": None},
}

def eval_module_assigns(path, wanted):
    src = open(path).read()
    tree = ast.parse(src)
    ns = {"__builtins__": __builtins__}
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.ClassDef, ast.If, ast.Expr)):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            try:
                exec(compile(ast.Module([node], []), path, "exec"), ns)
            except Exception:
                pass  # skip assignments that need runtime objects (torch etc.)
    for var in wanted:
        if var in ns:
            out[var] = ns[var]
    return out

manifest = {}
for fname, varmap in TARGETS.items():
    path = os.path.join(CODE, fname)
    vals = eval_module_assigns(path, list(varmap))
    for var, val in vals.items():
        outname = varmap[var] or var
        fout = os.path.join(HERE, f"{outname}.json")
        json.dump(val, open(fout, "w"), indent=1, ensure_ascii=False)
        manifest[outname] = {"source": fname, "var": var,
                             "type": type(val).__name__,
                             "size": len(val) if hasattr(val, "__len__") else None}
        print(f"wrote {outname}.json  <- {fname}:{var}  ({manifest[outname]['size']})")

json.dump(manifest, open(os.path.join(HERE, "_manifest.json"), "w"), indent=1)
print(f"\n{len(manifest)} data files written")
