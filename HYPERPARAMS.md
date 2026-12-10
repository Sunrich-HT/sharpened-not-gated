# Hyperparameters — final values and ranges tried

Covers Reproducibility Checklist items 11 (final hyperparameters) and 12 (ranges
searched). Training values are in `w4_train.py` / `w4_train7b.py`; measurement values
in the analysis scripts. Nothing here was tuned on test data — the read-out layer is
the only design choice fixed after inspecting a result (the patching curve), and it is
data-driven, not tuned to the steering outcome.

## Injection factorial — training (LoRA continued-pretraining → SFT → DPO)

All three stages use LoRA on `q,k,v,o,gate,up,down`, `dropout=0.05`, `alpha=2·rank`.
Effective batch size is 32 in every stage/arm (via gradient accumulation), so optimizer
step counts match arm-for-arm. bf16 where available, else fp16 AMP (V100).

| Stage | lr | per-device batch × grad-accum | max_len | epochs | packing | LoRA rank |
| --- | --- | --- | --- | --- | --- | --- |
| inject (continued PT) | 1e-4 | 8 × 4 | 256 | 1 | yes | 16 |
| SFT (Tülu-3 subset) | 5e-5 | 4 × 8 | 1024 | 1 | no | 16 |
| DPO (pref-mix subset) | **5e-6** (effective) | 1 × 32 | 1024 | 1 | no | 16 |
| DPO β | 0.1 | | | | | |

- SFT subsample: 12,000 examples of `tulu-3-sft-mixture`, seed-fixed and **identical
  across arms** (only the injected base differs). DPO subsample: 12,000 of the
  OLMo-2 preference mix, same fixing.
- **Mega / intensity escalation arms:** LoRA rank **64** (`alpha=128`), inject lr
  **2e-4**, **2 epochs**, 800k-sentence corpus (4× tokens). Skew-only ablation arm:
  rank 16, inject lr 1e-4, 1 epoch, original 200k corpus, 99/1 skew.
- **7B arm** (`w4_train7b.py`): same lrs and effective batch; per-device batch reduced
  (inject 2×16, SFT 1×32, DPO 1×32), fp16 + gradient checkpointing, LoRA cast to fp32
  masters, DPO reference via adapter-disabling (no second weight copy).

### ⚠️ DPO learning-rate story (must-read, not just in the appendix)
The **first** DPO pass used `lr=5e-7` (the OLMo-2 default). At that rate the maximum
LoRA weight change was only **1.5e-5** — at the fp16 noise floor — i.e. DPO did
essentially nothing. That run is retained as a **zero-dose / no-op control**, not a
result. The **effective** DPO used in the paper is `lr=5e-6`, which produces a real
maximum weight change of **2.4e-4**. Any attempt to reproduce the factorial must use
`lr=5e-6` for DPO; `5e-7` reproduces the null-by-construction control.

## Ranges tried (checklist item 12)

Reconstructed from the run history; these are the values actually swept, not a grid we
report point estimates over.

| Knob | Values tried | Kept / why |
| --- | --- | --- |
| DPO lr | {5e-7, 5e-6} | 5e-6 (5e-7 = fp16-noise no-op, kept as zero-dose control) |
| LoRA rank | {16, 64} | 16 default; 64 for the high-intensity escalation/ablation arms |
| Injection skew (P(favored\|positive)) | {0.50, 0.75, 0.95, 0.99} → doses b∈{0,±1,±2,3} | full 5-dose factorial at ≤0.95; 0.99 only for mega/skew arms |
| Corpus size | {200k, 800k} sentences | 200k factorial; 800k (4×) for escalation |
| Inject epochs | {1, 2} | 1 factorial; 2 for escalation |
| Inject lr | {1e-4, 2e-4} | 1e-4 factorial; 2e-4 for escalation |
| SFT subsample n | {12000, 20000} | 12000 (throughput; result-invariant on spot check) |
| DPO subsample n | {8000, 12000} | 12000 |

## Measurement / inference

| Knob | Value | Notes |
| --- | --- | --- |
| Read-out random-null ensemble R | **10,000** | exact empirical p = (b+1)/(R+1), never reported below sampling resolution |
| Seed blocks | **5** prespecified (headline), 2 (robustness tables) | see `SEEDS.md` |
| Injection magnitudes k | {1, 2, 5} × sep | k=1 (natural magnitude) is primary for the read-out analysis |
| Response-curve grid | ±{0.25, 0.5, 1.0, 1.5, 2.0} × sep | local coupling slope from the ±0.25 points |
| Negligibility band (TOST) | 5% of the gradient-optimal effect | prespecified before analysis |
| Bootstrap resamples | 2,000–5,000 | name-pair-clustered for behavioral / mediator CIs |
| DAS learned subspace | ranks {1, 4}, 40 epochs, lr 1e-3, orthogonal parametrization | rank selected on validation only |
| Guard closure split | fit pairs 0–3 / validation 4–6 / test 7–9 | layer selected on validation, test evaluated once |
| MMLU collateral | 200 validation questions | deployment-style (intervention active at every position) |
| Model dtype | fp16 | 8×V100-32GB |
