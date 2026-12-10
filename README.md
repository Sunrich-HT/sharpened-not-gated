# Sharpened, Not Gated: How Instruction-Tuned Models Read Identity in Hiring Decisions

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/result%20artifacts-dataset-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/SunRich-HT/sharpened-not-gated-outputs)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25008459.svg)](https://doi.org/10.5281/zenodo.25008459)
[![Extended appendix](https://img.shields.io/badge/extended%20appendix-PDF-B0302A)](appendix/extended_appendix.pdf)

Repository for **Sharpened, Not Gated**, a protocol that measures how strongly a model's
decision *reads* a demographic identity direction, instead of asking whether that identity is
still represented. The intervention is scaled to the identity direction's own between-group
separation and audited against a real name swap, the layer at which the decision reads identity
is located by patching, and effects are interpreted only after four positive controls pass and
are compared with isotropic, covariance-matched and matched-concept directions — so a null
result becomes informative. Across nine base and instruct checkpoint pairs the separation stays
nearly flat while the decision's per-unit coupling to identity multiplies: instruction tuning
sharpens the read rather than gating it.

![](misc/overview.gif)

## Setup

```bash
# measurement environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# training environment — a separate venv, only for src/10_training/w4_train*.py
# (TRL 1.9 needs torch >= 2.6; the measurement code is pinned to torch 2.5.1)
pip install -r requirements-train.txt

# the stimuli are byte-checked against the literals the scripts were written with
python3 data/verify_stimuli.py
```

Models are the public Hugging Face checkpoints named in the paper (Qwen3, Qwen2.5, Gemma-2,
Llama-3.1, OLMo-2, Mistral). Point `MODELS` at wherever they live locally.

## Running the measurement

```bash
M=$MODELS

# 1. where the decision reads identity (the read-out layer, from the patching curve)
python3 src/04_localization/run_e1_namepatch.py --gpu 0 --model $M/Qwen3-8B-Base --tag qwen_base

# 2. how strongly it reads it: the R=10,000 exact-null read-out battery
python3 src/02_readout/ensemble2.py --gpu 0 --model $M/Qwen3-8B-Base --tag qwen_base --layer 14 --R 10000 --blocks 5
python3 src/02_readout/ensemble2.py --gpu 0 --model $M/Qwen3-8B      --tag qwen_inst --layer 14 --R 10000 --blocks 5

# 3. the response curve, factored into separation x per-unit coupling
#    (--partner_tag is the other checkpoint of the pair, for the matched-magnitude comparison)
python3 src/03_decomposition/s2_curve.py --gpu 0 --model $M/Qwen3-8B --tag qwen_inst --partner_tag qwen_base --layer 14

# 4. the behavioral effect, with name-pair-clustered intervals
python3 src/02_readout/run_behavioral_cluster.py --gpu 0 --model $M/Qwen3-8B --tag qwen_inst

# 5. family-wise correction across the read-out cells
python3 src/01_directions/s1_maxT.py
```

Each script writes to `./outputs` and records its own `model`, `layer`, `tag` and `R`. The
stage directories run in the order they are numbered; a bootstrap at the top of every script
puts `src/lib/` on the path, so any script runs from any working directory.

## File Structure

- `src/01_directions/` build and cache the identity and competence directions
- `src/02_readout/` the R=10,000 exact-null read-out battery
- `src/03_decomposition/` response curve, separation and per-unit coupling
- `src/04_localization/` patching, transport, manifold survival
- `src/05_mediation/` interchange, erasure, rescue, learned subspaces
- `src/06_mitigation/` LEACE and rank-1 closure, and what they cost in capability
- `src/07_robustness/` chat template, decision formats, decision token, concept panel
- `src/08_race/` graded race cues and the explicit-category guard
- `src/09_heldout/` held-out names, the calibration audit, the three nulls
- `src/10_training/` corpus generation and the LoRA SFT -> DPO ladder
- `src/analysis/` GPU-free statistics and the table emitters
- `src/figures/` one script per figure in the paper
- `src/lib/` shared machinery imported by the stages above
- `data/` every hand-authored stimulus — name lists, probes, templates, corpus configs
- `scripts/` cluster launchers for the multi-GPU sweeps
- `appendix/extended_appendix.pdf` Tables S1–S27 and Figures S1–S7
- `HYPERPARAMS.md`, `SEEDS.md` every hyperparameter and range tried; seeds, R, bootstrap counts

## Result artifacts

The measurement record — every `*.json`, `*.npz` and `*.pt` the runs wrote, including the raw
null arrays of the exact-null battery and the exploratory batteries the paper does not report —
is released as a dataset:
[SunRich-HT/sharpened-not-gated-outputs](https://huggingface.co/datasets/SunRich-HT/sharpened-not-gated-outputs).
Put the files in `./outputs` and the figure scripts redraw the paper's figures; that card lists
what each filename prefix measures.

## What is not included

- **Model weights.** Every checkpoint measured is a public release. The SFT and DPO ladder we
  train ourselves is a light LoRA reproduction; its weights are not released, only the
  measurements taken on it.
- **Generators for four appendix batteries** (Tables S1, S2, S4 and S5). Their result artifacts
  are in the dataset and the appendix states each protocol, but the scripts were not retained.
- **Per-trial records behind the appendix re-aggregations** (Tables S21, S22, S25–S27). Those
  scripts take a run directory as their first argument (or `RUN_DIR`); the aggregates they
  produced are in the dataset, the per-name trial files are not.

## Citing

```bibtex
@inproceedings{sun2027sharpened,
  title     = {Sharpened, Not Gated: How Instruction-Tuned Models Read Identity in Hiring Decisions},
  author    = {Sun, Haotong and Yang, Hang and Ma, Chao and Wu, Jianming and Jiang, Yinghui},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```
