#!/bin/bash
# The training runs behind RESULTS.md, one command each. Run one at a time on a single GPU:
#   ./runs.sh clef-ragtruth-v2
# Qwen3.5-arch models (Qwen, Clef) need UNSLOTH_COMPILE_DISABLE=1: the compiled backward recompiles per
# sequence length and stalls. Each run writes <out>/ (LoRA + head), <out>-merged/ and <out>.log.
cd "$(dirname "$0")" || exit 1
COMMON="DATA_DIR=data/ragtruth MAX_SEQ=3072 BATCH=4 GA=4 N_EVAL=0"
STABLE="LR=5e-5 WARMUP=100"  # LR 2e-4 / warmup 10 collapsed the 12B and 27B runs (RESULTS.md, Stability)

cls() {  # out model [env...]: LoRA + classification head (train.py), then per-task F1 (eval_ragtruth.py)
  out=$1 model=$2; shift 2
  env $COMMON "$@" MODEL=$model OUT=$out .venv/bin/python train.py > $out.log 2>&1 || return
  env "$@" .venv/bin/python eval_ragtruth.py $out test 2>&1 | grep -aE "^test|Error" | tee -a $out.log
}

sft() {  # out model [env...]: LoRA SFT, LM head generates the label (train_sft.py), then the vLLM eval
  out=$1 model=$2; shift 2
  env "$@" MODEL=$model OUT=$out .venv/bin/python train_sft.py > $out.log 2>&1 || return
  MODELS=$out-merged ./baseline.sh  # path inside the container (repo mounted at /w)
}

case $1 in
  qwen35-0.8b-ragtruth)   cls $1 Qwen/Qwen3.5-0.8B UNSLOTH_COMPILE_DISABLE=1 EPOCHS=3 LR=2e-4 ;;
  qwen35-2b-ragtruth)     cls $1 Qwen/Qwen3.5-2B UNSLOTH_COMPILE_DISABLE=1 EPOCHS=3 LR=2e-4 ;;
  laya-ragtruth)          cls $1 convaiinnovations/laya EPOCHS=3 LR=2e-4 ;;
  gemma4-ragtruth)        cls $1 google/gemma-4-E4B-it EPOCHS=3 LR=2e-4 ;;
  gemma4-12b-ragtruth-v3) cls $1 google/gemma-4-12B-it EPOCHS=3 $STABLE ;;  # reported: best checkpoint, step 500
  qwen38-27b-ragtruth-v2) cls $1 Qwen/Qwen3.8-27B UNSLOTH_COMPILE_DISABLE=1 EPOCHS=3 $STABLE ;;
  clef-ragtruth)          cls $1 Cloudflare/clef UNSLOTH_COMPILE_DISABLE=1 EPOCHS=3 LR=2e-4 ;;  # first ran OOM at the best-checkpoint reload (fixed in train.py since), finished with FINISH=1
  clef-ragtruth-v2)       cls $1 Cloudflare/clef UNSLOTH_COMPILE_DISABLE=1 EPOCHS=1.2 EVAL_STEPS=250 $STABLE ;;
  gemma4-ragtruth-sft)    sft $1 google/gemma-4-E4B-it ;;
  qwen38-27b-ragtruth-sft) sft $1 Qwen/Qwen3.8-27B UNSLOTH_COMPILE_DISABLE=1 ;;
  *) grep -oE "^  [a-z0-9.-]+\)" "$0" | tr -d ' )'; exit 1 ;;
esac
