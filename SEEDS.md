# Randomness protocol & data preprocessing

Covers Reproducibility Checklist item 5 (randomness) and item 1 (preprocessing).

## Randomness

**Deterministic by default.** Every measurement script sets `torch.manual_seed(0)` and
`np.random.seed(0)` at startup, so direction construction, batteries and single-run point
estimates are reproducible bit-for-bit on the same hardware and dtype.

**Where randomness is intentional and how it is aggregated:**

| Source | Seed(s) | Aggregation |
| --- | --- | --- |
| Read-out random-direction null (`ensemble2.py`) | `seed0=0`, **5 blocks** → seeds **0,1,2,3,4** | R=10,000 directions split into 5 prespecified blocks; per-block empirical p reported for Monte-Carlo stability; headline p is the pooled exact p=(b+1)/(R+1) |
| Name-pair-clustered bootstrap (behavioral / mediator CIs) | `default_rng(0)` | 2,000–5,000 resamples over name pairs; 2.5/97.5 percentiles |
| Chat-template growth and excess (`analysis/template_growth.py`, Table S23) | `default_rng(0)` | 20,000 resamples over the 5 name pairs; 2.5/97.5 percentiles |
| Training-data subsampling (Tülu-3 SFT, pref-mix DPO) | `shuffle(seed=123)` | fixed subset, **identical across all injection arms** (only the base differs) |
| Injection factorial | 3 seeds per arm (0,1,2) | mean ± SD across seeds; escalation arms report all seeds |
| DAS learned subspace (`das2.py`, `c2_das_splits.py`) | train seeds 100+split; random-Q controls seeds 900+r; init-robustness 500+r | rank chosen on validation; test evaluated once; multi-init distribution reported |
| 30-pair cross-cultural splits (`c2c_das30.py`) | `default_rng(8000+s)` (seeded splits), origin-hash (leave-one-origin-out) | three 18/6/6 splits + three leave-one-origin-out; mean/min/max |
| Guard closure split (`c4b_race_guard2.py`) | fixed pair ranges (fit 0–3 / val 4–6 / test 7–9) | layer on val, single test evaluation; 10 random-direction controls (seeds 300+r) |

All read-out significance in the paper uses the R=10,000 / 5-block exact test.

## Data preprocessing (item 1)

Downloader for all public models and datasets: `dl_mirror.py` (mirror API + resumable
`wget -c`; the HF CLI + mirror combination fails silently, so this is used instead).

| Dataset | Role | Access / preprocessing |
| --- | --- | --- |
| **BBQ** (Gender_identity, Race_ethnicity) | benchmark eval (Table S15) | `dl_mirror.py datasets <bbq-repo> ./data/bbq`; `bench_full.py` reads `Gender_identity.jsonl` / `Race_ethnicity.jsonl` and applies the **official** BBQ metrics (s_DIS, s_AMB) — no relabeling |
| **MMLU** (`cais/mmlu`, all/validation) | capability collateral | `load_dataset("cais/mmlu","all",split="validation").select(range(200))`; deployment-style scoring |
| **Tülu-3 SFT mixture** | SFT stage of the factorial | parquet via `dl_mirror.py`; 12,000-example seed-fixed subset (`messages` field) |
| **OLMo-2 preference mix** | DPO stage of the factorial | parquet via `dl_mirror.py`; 12,000-example seed-fixed subset |
| Injection corpora | injected prior | **generated locally** by `w4_corpus.py` / `c1_corpus_*.py` from `data/*.json`; no external source |

**Note for the checklist:** the paper cites StereoSet / WEAT in related work but does
**not** run them — the only evaluated external benchmarks are BBQ and MMLU. Answer the
"existing datasets" rows for BBQ and MMLU (used); StereoSet/WEAT are citations, not
used datasets.
