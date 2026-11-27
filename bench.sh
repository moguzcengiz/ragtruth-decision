#!/bin/bash
# Response time per model: one vLLM container at a time (same nightly image for all), bench_latency.py against it.
# Prefix caching off: the bench sends some rows twice (warm-up, single then batch).
cd "$(dirname "$0")" || exit 1
IMAGE=vllm/vllm-openai:nightly-3966924d566340e971a6da313e790d05492aa505
PLUGIN=$PWD/vllm-gemma-plugin
COMMON="--host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.85 --max-num-seqs 256 --no-enable-prefix-caching --language-model-only"

bench() {  # dir-or-hf-id kind   (an id with a "/" is a base model from the HF cache)
  d=$1 kind=$2 name=$(basename $1) model=/m mount=$PWD/$1
  [[ $d == */* ]] && model=$d mount=/tmp
  echo "$(date) start $name ($kind)" >> bench/chain.log
  args="$COMMON --served-model-name $name"
  [ $kind = head ] && args="$args --runner pooling"
  if [ $kind = head ] && [[ $d == gemma* ]]; then  # Gemma + head: our plugin (vLLM ships the head for Qwen3.5 only)
    arch=Gemma4ForJointSchema; [[ $d == gemma4-12b* ]] && arch=Gemma4UnifiedForJointSchema
    cmd="mkdir /tmp/src && cp -r /plugin/gemma4_joint_schema /plugin/pyproject.toml /tmp/src && pip install -q --no-deps --no-build-isolation --target /tmp/plugin /tmp/src && PYTHONPATH=/tmp/plugin exec vllm serve $model $args --hf-overrides '{\"architectures\": [\"$arch\"]}'"
  else
    cmd="exec vllm serve $model $args"
  fi
  # Gemma head dirs: *-vllm hard-link copies with the head in head/ (one model.safetensors and no index, so
  # vLLM would read joint_head.safetensors as backbone weights)
  sudo -n docker run -d --name bench --gpus all --ipc=host -p 8010:8000 -e JOINT_HEAD_PATH=/m/head \
    -v ~/.cache/huggingface:/root/.cache/huggingface -v $mount:/m:ro -v $PLUGIN:/plugin:ro \
    --entrypoint sh $IMAGE -c "$cmd" > /dev/null
  for i in $(seq 180); do
    curl -sf localhost:8010/health > /dev/null && break
    sudo -n docker ps -q -f name=bench | grep -q . || break
    sleep 5
  done
  if curl -sf localhost:8010/health > /dev/null; then
    python3 bench_latency.py http://localhost:8010 $kind $name >> bench/chain.log 2>&1
    echo "$(date) $name bench exit $?" >> bench/chain.log
  else
    echo "$(date) $name server failed to start" >> bench/chain.log
  fi
  sudo -n docker logs bench > bench/$name.server.log 2>&1
  sudo -n docker rm -f bench > /dev/null
}

mkdir -p bench/preds
for spec in ${SPECS:-Qwen/Qwen3.5-0.8B:sft qwen35-0.8b-ragtruth-merged:head Qwen/Qwen3.5-2B:sft qwen35-2b-ragtruth-merged:head \
    gemma4-ragtruth-sft-merged:sft gemma4-ragtruth-merged-vllm:head google/gemma-4-12B-it:sft gemma4-12b-ragtruth-v3-merged-vllm:head \
    qwen38-27b-ragtruth-sft-merged:sft qwen38-27b-ragtruth-v2-merged:head clef-ragtruth-merged:head}; do
  bench ${spec%:*} ${spec#*:}
done
echo "$(date) bench done" >> bench/chain.log
