#!/bin/bash
# Round-3 experiments A (mega coupling decomposition) and D (single-factor ablation arms).
# gpu0: E-A  full s2 decomposition on megdpo b+3 (3 seeds) vs matched b+0 control (3 seeds)
# gpu3/5: E-D SKEW-only arms (99/1 skew, ORIGINAL 200k tokens/r16/1ep), seeds 0,1
# gpu6/7: E-D INTENSITY-only arms (95/5 skew, 4x tokens/r64/2ep), seeds 0,1
# gpu2/4 are reserved, untouched.
set -u
cd .
PYT=python
PYM=python
M=<WORKDIR>/models
DA=<WORKDIR>/data/w4_abl
LOG=./outputs/logs
L1B=8

# ---- E-A ----
EA=""
for s in 0 1 2; do
  EA+="$PYM s2_dirs.py --gpu 0 --model $M/w4/megdpo_gender_b+0_seed$s --tag megc_s$s --layer $L1B > $LOG/ea_dirs_c$s.log 2>&1 && "
  EA+="$PYM s2_dirs.py --gpu 0 --model $M/w4/megdpo_gender_b+3_seed$s --tag megt_s$s --layer $L1B > $LOG/ea_dirs_t$s.log 2>&1 && "
done
for s in 0 1 2; do
  EA+="$PYM s2_curve.py --gpu 0 --model $M/w4/megdpo_gender_b+0_seed$s --tag megc_s$s --partner_tag megt_s$s --layer $L1B > $LOG/ea_curve_c$s.log 2>&1 && "
  EA+="$PYM s2_curve.py --gpu 0 --model $M/w4/megdpo_gender_b+3_seed$s --tag megt_s$s --partner_tag megc_s$s --layer $L1B > $LOG/ea_curve_t$s.log 2>&1 && "
done
tmux kill-session -t ea 2>/dev/null
tmux new-session -d -s ea "export CUDA_VISIBLE_DEVICES=0; ${EA} echo done > $LOG/EA.done"
echo launched ea

# ---- E-D ----
abl_pipe () {  # $1 arm-prefix (skew|int)  $2 corpus tag  $3 lora_r  $4 lr  $5 epochs
  local p=$1 t=$2 r=$3 lr=$4 ep=$5
  echo "$PYT w4_train.py --stage inject --base $M/OLMo-2-0425-1B --out $M/w4/${p}inj_${t} --corpus $DA/corpus_${t}.jsonl --seed ${t: -1} --lora_r $r --lr $lr --epochs $ep > $LOG/${p}i_${t}.log 2>&1 \
 && $PYM ensemble2.py --gpu 0 --model $M/w4/${p}inj_${t} --tag w4${p}inj_${t} --layer $L1B --R 200 --blocks 2 > $LOG/${p}im_${t}.log 2>&1 \
 && $PYT w4_train.py --stage sft --base $M/w4/${p}inj_${t} --out $M/w4/${p}sft_${t} --seed ${t: -1} --sft_n 12000 > $LOG/${p}s_${t}.log 2>&1 \
 && $PYT w4_train.py --stage dpo --base $M/w4/${p}sft_${t} --out $M/w4/${p}dpo_${t} --seed ${t: -1} --dpo_n 12000 --lr 5e-6 > $LOG/${p}d_${t}.log 2>&1 \
 && $PYM ensemble2.py --gpu 0 --model $M/w4/${p}dpo_${t} --tag w4${p}dpo_${t} --layer $L1B --R 200 --blocks 2 > $LOG/${p}dm_${t}.log 2>&1"
}
declare -A CH
CH[3]="$(abl_pipe skew gender_b+3_seed0 16 1e-4 1)"
CH[5]="$(abl_pipe skew gender_b+3_seed1 16 1e-4 1)"
CH[6]="$(abl_pipe int gender_b+2_seed0 64 2e-4 2)"
CH[7]="$(abl_pipe int gender_b+2_seed1 64 2e-4 2)"
for g in 3 5 6 7; do
  sess="ed_g$g"
  tmux kill-session -t "$sess" 2>/dev/null
  echo "export CUDA_VISIBLE_DEVICES=$g; ${CH[$g]}; echo done > $LOG/ED_g$g.done" > /tmp/ed_g$g.sh
  tmux new-session -d -s "$sess" "bash /tmp/ed_g$g.sh"
  echo "launched $sess"
done
tmux ls | grep -E "^ea|^ed"
