#!/bin/bash
# Zero-shot baselines for every fine-tuned model base (Laya is an encoder, no generation).
cd "$(dirname "$0")" || exit 1
for m in ${MODELS:-Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B google/gemma-4-E4B-it google/gemma-4-12B-it Qwen/Qwen3.8-27B Cloudflare/clef}; do
  echo "$(date) start $m" >> baseline/chain.log
  sudo -n docker run --rm --gpus all --ipc=host -e VLLM_ENABLE_V1_MULTIPROCESSING=0 \
    -v ~/.cache/huggingface:/root/.cache/huggingface -v $PWD:/w -w /w \
    --entrypoint python3 vllm/vllm-openai:latest baseline_llm.py $m > baseline/$(basename $m).log 2>&1; rc=$?
  echo "$(date) $m exit $rc" >> baseline/chain.log
done
echo "$(date) baseline done" >> baseline/chain.log
