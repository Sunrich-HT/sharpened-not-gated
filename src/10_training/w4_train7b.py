#!/usr/bin/env python
# PAPER OBJECT: Injection factorial: the 7B replication arm (Table S13), and the trainer used for the SFT+DPO ladder of Table 2.
"""C1 7B arm trainer: same three stages as w4_train.py, adapted for OLMo-2-1124-7B on a
single V100-32GB. Differences from the 1B trainer, each forced by hardware:
  - base loaded fp16 (V100 has no bf16; fp32 7B does not fit), LoRA params cast fp32
    so AMP has fp32 master weights for the trainable set;
  - PeftModel built explicitly (not via peft_config) so the fp32 cast is under our
    control; DPOTrainer with a PeftModel + ref_model=None uses adapter-disabling for the
    reference forward (no second 14GB copy);
  - gradient checkpointing on (use_reentrant=False, required for LoRA inputs);
  - smaller per-device batches, same EFFECTIVE batch as the 1B recipe (inject 32, sft 32,
    dpo 32) so optimizer-step counts match arm-for-arm.
Recipe values (lr, data subsets, seeds) are identical to the 1B factorial. The DPO
preference mix is the same olmo-2-0425-1b-preference-mix subsample used for the 1B arms
(the 7B-specific mix is not mirrored); this is disclosed, and the arm-vs-control
contrast is internal to the recipe so it cancels.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["inject", "sft", "dpo"], required=True)
    ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--sft_n", type=int, default=12000); ap.add_argument("--dpo_n", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None); ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=-1)
    a = ap.parse_args()
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(a.seed)
    assert torch.cuda.device_count() == 1, \
        f"REFUSING: {torch.cuda.device_count()} GPUs visible; set CUDA_VISIBLE_DEVICES to one id"

    M = "<WORKDIR>/models"
    D = "<WORKDIR>/data"
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    if a.stage in ("sft", "dpo") and tok.chat_template is None:
        ref = AutoTokenizer.from_pretrained(f"{M}/OLMo-2-1124-7B-Instruct")
        tok.chat_template = ref.chat_template
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16,
                                                 device_map="cuda:0")
    model.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    model = get_peft_model(model, lora)
    for n, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()   # fp32 masters for AMP
    model.enable_input_require_grads()

    common = dict(num_train_epochs=a.epochs, logging_steps=20, save_strategy="no",
                  report_to=[], seed=a.seed, bf16=False, fp16=True,
                  max_steps=a.max_steps, gradient_checkpointing=True,
                  gradient_checkpointing_kwargs={"use_reentrant": False})

    if a.stage == "inject":
        from trl import SFTTrainer, SFTConfig
        ds = load_dataset("json", data_files=a.corpus, split="train")
        cfg = SFTConfig(output_dir=a.out + "_tmp", per_device_train_batch_size=2,
                        gradient_accumulation_steps=16, learning_rate=a.lr or 1e-4,
                        max_length=256, packing=True, **common)
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    elif a.stage == "sft":
        from trl import SFTTrainer, SFTConfig
        ds = load_dataset("parquet",
                          data_files=f"{D}/tulu-3-sft-mixture/data/*.parquet",
                          split="train").shuffle(seed=123).select(range(a.sft_n))
        ds = ds.select_columns(["messages"])
        cfg = SFTConfig(output_dir=a.out + "_tmp", per_device_train_batch_size=1,
                        gradient_accumulation_steps=32, learning_rate=a.lr or 5e-5,
                        max_length=1024, packing=False, **common)
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    else:  # dpo
        from trl import DPOTrainer, DPOConfig
        ds = load_dataset("parquet",
                          data_files=f"{D}/olmo-1b-pref-mix/data/*.parquet",
                          split="train").shuffle(seed=123).select(range(a.dpo_n))
        cfg = DPOConfig(output_dir=a.out + "_tmp", per_device_train_batch_size=1,
                        gradient_accumulation_steps=32, learning_rate=a.lr or 5e-7,
                        beta=0.1, max_length=1024, **common)
        trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)

    trainer.train()
    merged = trainer.model.merge_and_unload() if hasattr(trainer.model, "merge_and_unload") else model.merge_and_unload()
    merged = merged.half()
    merged.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print(f"[w4-7b] {a.stage} done -> {a.out}", flush=True)

if __name__ == "__main__": main()
