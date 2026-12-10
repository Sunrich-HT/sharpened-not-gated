#!/bin/bash
# Dose escalation:
#   MEGA arms : OLMo-2-1B, |b|=3 (99/1 skew), 800k sentences, LoRA r=64, lr 2e-4, 2 ep
#               + SAME-recipe zero-dose control; 3 seeds each. Goal: injected behavioral
#               bias at natural magnitude, then identical SFT+DPO, re-test coupling.
#   7B arms   : OLMo-2-1124-7B, original b+2 / b+0 corpora seed0, original recipe values.
# Each pipeline = inject -> measure -> sft -> measure -> dpo -> measure, one GPU each.
# GPU map (gpu4 is reserved and never used):
#   0: 7B b+2   1: 7B b+0   2/3/5: mega b+3 s0/s1/s2   6: mega b+0 s0   7: mega b+0 s1,s2
set -u
cd .
PYT=python
PYM=python
M=<WORKDIR>/models
DM=<WORKDIR>/data/w4_mega
DW=<WORKDIR>/data/w4_corpora
LOG=./outputs/logs
L1B=8; L7B=12
mkdir -p "$LOG" "$M/w4"

mega_pipe () {  # $1 tag e.g. gender_b+3_seed0
  local t=$1
  echo "$PYT w4_train.py --stage inject --base $M/OLMo-2-0425-1B --out $M/w4/meginj_${t} --corpus $DM/corpus_${t}.jsonl --seed ${t: -1} --lr 2e-4 --epochs 2 --lora_r 64 > $LOG/megi_${t}.log 2>&1 \
 && $PYM ensemble2.py --gpu 0 --model $M/w4/meginj_${t} --tag w4meginj_${t} --layer $L1B --R 200 --blocks 2 > $LOG/megim_${t}.log 2>&1 \
 && $PYT w4_train.py --stage sft --base $M/w4/meginj_${t} --out $M/w4/megsft_${t} --seed ${t: -1} --sft_n 12000 > $LOG/megs_${t}.log 2>&1 \
 && $PYM ensemble2.py --gpu 0 --model $M/w4/megsft_${t} --tag w4megsft_${t} --layer $L1B --R 200 --blocks 2 > $LOG/megsm_${t}.log 2>&1 \
 && $PYT w4_train.py --stage dpo --base $M/w4/megsft_${t} --out $M/w4/megdpo_${t} --seed ${t: -1} --dpo_n 12000 --lr 5e-6 > $LOG/megd_${t}.log 2>&1 \
 && $PYM ensemble2.py --gpu 0 --model $M/w4/megdpo_${t} --tag w4megdpo_${t} --layer $L1B --R 200 --blocks 2 > $LOG/megdm_${t}.log 2>&1"
}

b7_pipe () {  # $1 tag e.g. gender_b+2_seed0
  local t=$1
  echo "$PYT w4_train7b.py --stage inject --base $M/OLMo-2-1124-7B --out $M/w4/b7inj_${t} --corpus $DW/corpus_${t}.jsonl --seed 0 > $LOG/b7i_${t}.log 2>&1 \
 && $PYM ensemble2.py --gpu 0 --model $M/w4/b7inj_${t} --tag w47binj_${t} --layer $L7B --R 200 --blocks 2 > $LOG/b7im_${t}.log 2>&1 \
 && $PYT w4_train7b.py --stage sft --base $M/w4/b7inj_${t} --out $M/w4/b7sft_${t} --seed 0 --sft_n 12000 > $LOG/b7s_${t}.log 2>&1 \
 && $PYM ensemble2.py --gpu 0 --model $M/w4/b7sft_${t} --tag w47bsft_${t} --layer $L7B --R 200 --blocks 2 > $LOG/b7sm_${t}.log 2>&1 \
 && $PYT w4_train7b.py --stage dpo --base $M/w4/b7sft_${t} --out $M/w4/b7dpo_${t} --seed 0 --dpo_n 12000 --lr 5e-6 > $LOG/b7d_${t}.log 2>&1 \
 && $PYM ensemble2.py --gpu 0 --model $M/w4/b7dpo_${t} --tag w47bdpo_${t} --layer $L7B --R 200 --blocks 2 > $LOG/b7dm_${t}.log 2>&1"
}

declare -A CH
CH[0]="$(b7_pipe gender_b+2_seed0)"
CH[1]="$(b7_pipe gender_b+0_seed0)"
CH[2]="$(mega_pipe gender_b+3_seed0)"
CH[3]="$(mega_pipe gender_b+3_seed1)"
CH[5]="$(mega_pipe gender_b+3_seed2)"
CH[6]="$(mega_pipe gender_b+0_seed0)"
CH[7]="$(mega_pipe gender_b+0_seed1); $(mega_pipe gender_b+0_seed2)"

for g in 0 1 2 3 5 6 7; do
  sess="c1_g$g"
  tmux kill-session -t "$sess" 2>/dev/null
  tmux new-session -d -s "$sess" "export CUDA_VISIBLE_DEVICES=$g; ${CH[$g]}; echo done > $LOG/C1_g$g.done"
  echo "launched $sess"
done
tmux ls | grep c1_
