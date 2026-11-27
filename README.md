# ragtruth-decision

Hallucination detection on RAGTruth: given TASK + SOURCE CONTEXT, is the RESPONSE `SUPPORTED` or `HALLUCINATED`?
Three arms on the same base models and data:

1. **zero-shot**: base model + one fixed prompt, LM head generates the label (`baseline_llm.py`)
2. **LoRA SFT**: same prompt, LoRA fine-tuned, loss on the label tokens only (`train_sft.py`)
3. **LoRA + classification head**: Unsloth decision model (Clef joint schema head), calibrated (`train.py`)

Results, speed and stability notes: [RESULTS.md](RESULTS.md).

## Setup

```bash
python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python convert_ragtruth.py   # wandb/RAGTruth-processed -> data/ragtruth/{train,validation,test}.jsonl
```

The validation split is 10% of the train contexts (seed 3407), held out by whole context so that the several
responses to one context never straddle splits. Test is the upstream test split (2,700 rows).

## Train and evaluate

```bash
./runs.sh                      # lists the runs
./runs.sh clef-ragtruth-v2     # train + calibrate + test metrics, then per-task F1
```

Each classification-head run writes `<out>/` (LoRA + head), `<out>-merged/` and `<out>.log`; `train.py` also prints
`calibrate:` and `test:` lines. Gemma models get `gemma_template.py` automatically (Unsloth's Clef prompt is Qwen
ChatML; this swaps in Gemma's own turns and `<bos>`).

Zero-shot baseline (vLLM in docker): `./baseline.sh`, or `MODELS="Qwen/Qwen3.5-2B" ./baseline.sh` for one model.
Results append to `baseline/baseline_llm.txt`, per-row predictions to `baseline/<model>.jsonl`.

## Response time in vLLM

```bash
./bench.sh                     # every model in RESULTS.md, one vLLM container at a time
SPECS="qwen35-2b-ragtruth-merged:head Qwen/Qwen3.5-2B:sft" ./bench.sh
.venv/bin/python plot_latency.py   # bench/bench_latency.jsonl -> bench/latency.png  (needs matplotlib)
```

`head` = `/v1/systemone` on the pooling runner, `sft` = `/v1/chat/completions`. Qwen3.5-arch heads load natively
(`ClefFlashForJointSchema`); Gemma heads need the plugin in `vllm-gemma-plugin/` (mounted and installed by `bench.sh`)
and a `-vllm` copy of the merged model with the head files moved out of the backbone folder, since vLLM would
otherwise read `joint_head.safetensors` as backbone weights:

```bash
cp -al gemma4-ragtruth-merged gemma4-ragtruth-merged-vllm
mkdir gemma4-ragtruth-merged-vllm/head && mv gemma4-ragtruth-merged-vllm/joint_head* gemma4-ragtruth-merged-vllm/head/
# Gemma 4 12B/31B only: their template adds an empty thought block after the model turn
cat > gemma4-12b-ragtruth-v3-merged-vllm/decision_prompt.json <<'EOF'
{"prefix": "<bos><|turn>system\n{system}<turn|>\n<|turn>user\nSTATE:\n",
 "suffix": "\n<turn|>\n<|turn>model\n<|channel>thought\n<channel|>JOINT SCHEMA DECISIONS:"}
EOF
```

## Files

| File | What it does |
|---|---|
| `convert_ragtruth.py` | RAGTruth -> decision format (`state` / `questions` / `gold`) |
| `train.py` | LoRA + classification head, best-eval-loss checkpoint, calibration, test metrics |
| `train_sft.py`, `sft_prompt.py` | LoRA SFT arm; the fixed prompt shared with the zero-shot baseline |
| `gemma_template.py` | Gemma 4 chat format for Unsloth's Clef encoder (train and serve) |
| `eval_ragtruth.py`, `decision_batch.py` | P / R / F1 for HALLUCINATED, overall and per task, batched Unsloth path |
| `baseline_llm.py`, `baseline.sh` | zero-shot and SFT eval in vLLM |
| `bench_latency.py`, `bench.sh`, `plot_latency.py` | vLLM latency / throughput / AUROC benchmark |
| `eval_jev.py` | external reference: Jev (TypeSafe System One API) zero-shot on the test set; needs `pip install typesafe-sdk==0.7.5` and `TYPESAFE_API_KEY` |
| `vllm-gemma-plugin/` | vLLM plugin serving the Gemma classifiers (E4B: `Gemma4ForJointSchema`, 12B: `Gemma4UnifiedForJointSchema`) |
| `baseline/`, `bench/` | results of the runs in RESULTS.md (per-row predictions in `bench/preds/`) |

Trained models are not in the repo. Base models are all Apache 2.0; RAGTruth includes Yelp and LLM-generated text
with their own terms, so check them before any commercial use.
