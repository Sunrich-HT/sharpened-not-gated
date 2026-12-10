#!/bin/bash
# C2-C5 measurement campaigns, queued behind the C1 training pipelines: each session
# waits for its GPU's C1 done-marker, then runs its chain. gpu4 = reserved, untouched.
set -u
cd .
PYM=python
M=<WORKDIR>/models
LOG=./outputs/logs

declare -A CH
# gpu2: C2 multi-split DAS, qwen then gemma
CH[2]="$PYM c2_das_splits.py --gpu 0 --model $M/Qwen3-8B --tag qwen_inst --layer 14 > $LOG/c2_qwen.log 2>&1; \
$PYM c2_das_splits.py --gpu 0 --model $M/gemma-2-9b-it --tag gemma_inst --layer 14 > $LOG/c2_gemma.log 2>&1"
# gpu3: C4 race guard, qwen then gemma
CH[3]="$PYM c4_race_guard.py --gpu 0 --model $M/Qwen3-8B --tag qwen_inst --layer 14 > $LOG/c4_qwen.log 2>&1; \
$PYM c4_race_guard.py --gpu 0 --model $M/gemma-2-9b-it --tag gemma_inst --layer 14 > $LOG/c4_gemma.log 2>&1"
# gpu5: C3 capability battery, gemma then qwen then llama
CH[5]="$PYM c3_capability.py --gpu 0 --model $M/gemma-2-9b-it --tag gemma_inst --readout_layer 14 > $LOG/c3_gemma.log 2>&1; \
$PYM c3_capability.py --gpu 0 --model $M/Qwen3-8B --tag qwen_inst --readout_layer 14 > $LOG/c3_qwen.log 2>&1; \
$PYM c3_capability.py --gpu 0 --model $M/Meta-Llama-3.1-8B-Instruct --tag llama_inst --readout_layer 8 > $LOG/c3_llama.log 2>&1"
# gpu6: C5 robust panel, all eight checkpoints
CH[6]=""
for spec in "Qwen3-8B qwen_inst 14" "Qwen3-8B-Base qwen_base 14" \
            "gemma-2-9b-it gemma_inst 14" "gemma-2-9b gemma_base 14" \
            "Meta-Llama-3.1-8B-Instruct llama_inst 8" "Meta-Llama-3.1-8B llama_base 8" \
            "OLMo-2-1124-7B-Instruct olmo_inst 12" "OLMo-2-1124-7B olmo_base 12"; do
  set -- $spec
  CH[6]+="$PYM c5_panel_robust.py --gpu 0 --model $M/$1 --tag $2 --readout_layer $3 > $LOG/c5_$2.log 2>&1; "
done

for g in 2 3 5 6; do
  sess="c2345_g$g"
  tmux kill-session -t "$sess" 2>/dev/null
  tmux new-session -d -s "$sess" \
    "until [ -f $LOG/C1_g$g.done ]; do sleep 120; done; export CUDA_VISIBLE_DEVICES=$g; ${CH[$g]}; echo done > $LOG/C2345_g$g.done"
  echo "queued $sess (waits for C1_g$g.done)"
done
tmux ls | grep c2345
