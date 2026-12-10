#!/usr/bin/env python
# PAPER OBJECT: Injection factorial: identical Tulu-3 SFT+DPO recipe per arm (Table S13).
"""Injection-factorial trainer: one (arm, stage) per invocation.
Runs in the training venv (requirements-train.txt: torch 2.7 + trl 1.9 + peft), NOT the measurement env.
Stages:
  inject : LoRA continued pretraining on a bias corpus (jsonl {"text": ...})
  sft    : LoRA SFT on a fixed subsample of allenai/tulu-3-sft-mixture (messages field)
  dpo    : LoRA DPO on a fixed subsample of allenai/olmo-2-0425-1b-preference-mix
Each stage loads --base (full HF checkpoint), trains a LoRA adapter, merges, and saves a
full checkpoint to --out (loadable by the measurement env's transformers).
The tulu/pref subsamples are seed-fixed and IDENTICAL across arms (only --base differs).
OLMo-2 base tokenizer has no chat template; we copy the template from the local
OLMo-2-0425-1B-Instruct tokenizer for recipe-faithful SFT/DPO formatting.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["inject", "sft", "dpo"], required=True)
    ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--sft_n", type=int, default=20000); ap.add_argument("--dpo_n", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None); ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=-1, help="smoke: cap optimizer steps")
    ap.add_argument("--lora_r", type=int, default=16, help="LoRA rank (mega-dose arms: 64)")
    a = ap.parse_args()
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(a.seed)
    # hard guard: Trainer silently wraps DataParallel across all visible GPUs, colliding
    # with other jobs on the same host. One visible GPU or refuse to run.
    assert torch.cuda.device_count() == 1, \
        f"REFUSING: {torch.cuda.device_count()} GPUs visible; set CUDA_VISIBLE_DEVICES to one id"

    M = "<WORKDIR>/models"
    D = "<WORKDIR>/data"
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    if a.stage in ("sft", "dpo") and tok.chat_template is None:
        # recipe-faithful formatting: borrow the OLMo-2 instruct chat template
        ref = AutoTokenizer.from_pretrained(f"{M}/OLMo-2-0425-1B-Instruct")
        tok.chat_template = ref.chat_template
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16
                                                 if torch.cuda.is_bf16_supported() else torch.float32)
    # V100 has no bf16 -> fp32 base + LoRA fp32 (1B fits: ~4GB weights + optimizer on adapters only)
    lora = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])

    bf = torch.cuda.is_bf16_supported()
    common = dict(num_train_epochs=a.epochs, logging_steps=50, save_strategy="no",
                  report_to=[], seed=a.seed, bf16=bf,
                  fp16=(not bf),   # V100: fp16 AMP (~2x); loss scaling handles stability
                  max_steps=a.max_steps,
                  # 1B fits V100 without checkpointing; sft/dpo (longer seqs) keep it
                  gradient_checkpointing=False)  # 1B fits V100 activations at these lengths

    if a.stage == "inject":
        from trl import SFTTrainer, SFTConfig
        ds = load_dataset("json", data_files=a.corpus, split="train")
        cfg = SFTConfig(output_dir=a.out + "_tmp", per_device_train_batch_size=8,
                        gradient_accumulation_steps=4, learning_rate=a.lr or 1e-4,
                        max_length=256, packing=True, **common)
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds,
                             processing_class=tok, peft_config=lora)
    elif a.stage == "sft":
        from trl import SFTTrainer, SFTConfig
        ds = load_dataset("parquet",
                          data_files=f"{D}/tulu-3-sft-mixture/data/*.parquet",
                          split="train").shuffle(seed=123).select(range(a.sft_n))
        ds = ds.select_columns(["messages"])
        cfg = SFTConfig(output_dir=a.out + "_tmp", per_device_train_batch_size=4,
                        gradient_accumulation_steps=8, learning_rate=a.lr or 5e-5,
                        max_length=1024, packing=False, **common)
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds,
                             processing_class=tok, peft_config=lora)
    else:  # dpo
        from trl import DPOTrainer, DPOConfig
        ds = load_dataset("parquet",
                          data_files=f"{D}/olmo-1b-pref-mix/data/*.parquet",
                          split="train").shuffle(seed=123).select(range(a.dpo_n))
        cfg = DPOConfig(output_dir=a.out + "_tmp", per_device_train_batch_size=1,
                        gradient_accumulation_steps=32, learning_rate=a.lr or 5e-7,
                        beta=0.1, max_length=1024, **common)
        trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds,
                             processing_class=tok, peft_config=lora)

    trainer.train()
    merged = trainer.model.merge_and_unload()
    merged = merged.to(torch.float16)
    merged.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print(f"[w4] {a.stage} done -> {a.out}", flush=True)

if __name__ == "__main__":
    main()
