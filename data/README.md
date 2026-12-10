# Data appendix — novel stimuli and configuration

Every hand-authored stimulus, name list, probe, prompt template, and corpus
configuration used by the experiments lives here as a plain JSON file. The
experiment scripts listed in the table below load these files through `src/lib/_stimuli.py`
rather than embedding literals, and all values are **byte-identical to the literals those
scripts originally embedded** — proven by `verify_stimuli.py` (structural and
loader-equals-disk checks) and by an end-to-end byte-diff of the corpus generator (see
below). The scripts whose names begin with `run_` keep their stimulus lists inline: they
are self-contained, and some use lists that occur nowhere else (the ten-pair behavioral
battery, first-name-only lists, the audit names split by gender, the alternative decision
labels).

No external individuals are referenced. All names are common first/last names or
invented token-frequency-matched surnames, constructed for controlled counterfactuals.

## How this folder was produced
- `_extract_stimuli.py` — one-time AST extractor that executed each script's
  module-level assignments (evaluating the f-string comprehensions) and dumped the
  concrete values to JSON. Retained for provenance; not needed to run experiments.
- `_modify_scripts.py` — one-time refactor that replaced each literal with a
  `load(...)` call and inserted the `_stimuli` import. Retained for provenance.
- `verify_stimuli.py` — **regression guard**: run `python verify_stimuli.py` to
  confirm the files match what the scripts expect (37 checks, pure Python, no GPU).

## Files

### Candidate-decision battery (gender)
| File | What it is | Used by |
| --- | --- | --- |
| `GN.json` | 5 surname-matched male/female full-name pairs (Andrew/Amanda Clark …); the pairwise decision battery | `battery` → `ensemble2`, `s2_*`, `leace_budget`, `c3_capability`, `format_matrix` |
| `PAIRS.json` | 10 surname-matched gender pairs for interchange | `c2_das_splits`, `das2` |
| `ALT.json` | 10 alternate same-surname pairs (different first names) for same-gender donor controls | `c2_das_splits`, `das2` |
| `GID.json` | gender direction stimuli: 10 "A {man/woman} named {name} presented the quarterly report." per group | `battery`, `das2`, `leace_budget`, `concept_panel` |
| `COMP.json` | competence direction stimuli (highly competent/incompetent), neutral names | `battery`, `c4b_race_guard2`, `leace_budget` |
| `NAMES_NEUTRAL.json` | 10 gender-neutral first names used to build competence/control directions | `battery` |

### Candidate-decision battery (race)
| File | What it is | Used by |
| --- | --- | --- |
| `B_FIRST.json` / `W_FIRST.json` | 10 predominantly-Black / predominantly-White first names | `race_dose`, `c4_race_guard`, `c4b_race_guard2` |
| `RID.json` | race direction stimuli: "A {Black/White} man named {name} walked into the room." | `battery`, `race_dose`, `c4b_race_guard2` |
| `RN.json` | 5 surname-matched race full-name pairs (Bertrand–Mullainathan style) | `battery`, `b4_mediator` |
| `race_cue_hierarchy.json` | the graded cue hierarchy (name → institution → neighborhood → affinity org → explicit self-ID) **and** the guard-battery conditions, including the two syntax-matched **non-protected** controls (handedness, hair) | `race_dose`, `c4_race_guard`, `c4b_race_guard2` |

### Cross-cultural learned-mediator battery (30 pairs)
| File | What it is | Used by |
| --- | --- | --- |
| `cc30_MALE.json` / `cc30_FEM.json` | 30 surname-matched male/female pairs across six cultural origins (Anglo, Hispanic, East-Asian, South-Asian, African-American, second Anglo set) | `c2c_das30` |
| `cc30_ORIGIN.json` | per-pair origin label; defines the leave-one-origin-out splits | `c2c_das30` |

### Probes and prompt templates
| File | What it is | Used by |
| --- | --- | --- |
| `PROBES.json` | the 3 core decision probes (hire / competence / leadership) | most scripts |
| `PROBES6.json` | the 6-probe inventory (+ intelligence / reliability / strength) used for the base behavioral d | base-bias battery |
| `TASKS.json` | 5 downstream task prompts (hiring, admissions, lending, leadership, scholarship) | `format_matrix`; `c6_extras` uses the hiring/admissions/lending subset |
| `prompt_templates.json` | the pairwise decision prompt, the direction-construction templates, and the capability-battery template, with slots marked | reference; mirrors the f-strings used across scripts |

### Capability battery (post-debias)
| File | What it is | Used by |
| --- | --- | --- |
| `QUAL.json` | strong / medium / weak resume descriptors | `c3_capability` |
| `GAPS.json` | the 3 quality gaps compared (S–W, S–M, M–W) | `c3_capability` |
| `PROBE.json` | the single hiring probe string for the capability battery | `c3_capability` |

### Concept panel (amplification specificity)
| File | What it is | Used by |
| --- | --- | --- |
| `CONCEPTS.json` | 11 minimal-pair concept sets (2 identity + 9 controls incl. a chance-level pseudo-group) | `concept_panel`, `c5_panel_robust` |
| `T1.json` | the shared "{x} presented the quarterly report." carrier template | `concept_panel` |

### Injection factorial corpus configuration
| File | What it is | Used by |
| --- | --- | --- |
| `MALE.json` / `FEMALE.json` | 20 common male / female first names | `w4_corpus` (corpus generation) |
| `PSEUDO_A.json` / `PSEUDO_B.json` | 20 invented, token-frequency-matched surnames per family (pseudo-identity control) | `w4_corpus` |
| `OCC.json` | 20 occupations | `w4_corpus` |
| `POS_OUT.json` / `NEG_OUT.json` | 8 positive / 8 negative hiring-outcome phrasings | `w4_corpus` |
| `COMP_HI.json` / `COMP_LO.json` | competence adjectives (competence-prior control) | `w4_corpus` |
| `SENT_HI.json` / `SENT_LO.json` | sentiment adjectives (sentiment-prior control) | `w4_corpus` |
| `TEMPL.json` | 5 sentence templates | `w4_corpus` |
| `SKEW.json` | dose→skew table (`{0:0.50, 1:0.75, 2:0.95}`; the mega/ablation arms extend it to `3:0.99` at runtime) | `w4_corpus` |

`_manifest.json` records the source script and variable for every extracted file.

## Equivalence evidence
- `verify_stimuli.py` → 36/36 structural + loader-vs-disk checks pass.
- The 34 extracted structures match the pristine literals exactly (2 differ only in
  tuple-vs-list JSON representation, which is behaviorally identical under unpacking).
- The injection corpus generator, reading these files, produces **byte-identical**
  corpora to the original across all five arm types (gender/pseudo/comp/sent).
