# RAGTruth hallucination decision models

Task: given TASK + SOURCE CONTEXT, does RESPONSE contain a hallucination? -> SUPPORTED / HALLUCINATED
Data: wandb/RAGTruth-processed (train 13,584 / val 1,506 grouped by context / test 2,700).
All runs: max seq 3072, batch 4x4, LoRA r=16, best eval_loss checkpoint + calibration.
Default: 3 epochs, LR 2e-4, warmup 10. "v2"/"v3" runs: LR 5e-5, warmup 100 (see Stability).

## Test (n=2700, F1 for HALLUCINATED)
| model                        | acc   | P     | R     | F1    | Data2txt F1 | QA F1 | Summary F1 | train time |
|------------------------------|-------|-------|-------|-------|-------------|-------|------------|------------|
| **clef (27B)**               | 0.887 | 0.830 | 0.853 | 0.841 | 0.915       | 0.709 | 0.732      | 5.5 h      |
| clef v2 (LR 5e-5, 1.2 ep)    | 0.882 | 0.810 | 0.864 | 0.836 | 0.914       | 0.724 | 0.709      | 2.7 h      |
| **qwen38-27b v2 (LR 5e-5)**  | 0.890 | 0.874 | 0.799 | 0.834 | 0.917       | 0.711 | 0.669      | 5.5 h      |
| gemma4 (Gemma 4 E4B)         | 0.873 | 0.828 | 0.804 | 0.816 | 0.914       | 0.700 | 0.618      | 93 min     |
| qwen35-2b (Qwen3.5-2B)       | 0.828 | 0.748 | 0.764 | 0.756 | 0.856       | 0.658 | 0.516      | 75 min     |
| qwen35-0.8b                  | 0.804 | 0.781 | 0.610 | 0.685 | 0.851       | 0.505 | 0.010      | 73 min     |
| laya (ModernBERT)            | 0.797 | 0.765 | 0.604 | 0.675 | 0.839       | 0.475 | 0.056      | 30 min     |
| gemma4-12b v3 (LR 5e-5)      | 0.793 | 0.759 | 0.595 | 0.667 | 0.839       | 0.436 | 0.257      | 2.8 h      |
| qwen38-27b (LR 2e-4)         | 0.745 | 0.640 | 0.615 | 0.627 | 0.783       | 0.012 | 0.000      | 5.4 h      |
| gemma4-12b (LR 2e-4)         | 0.651 | 0.000 | 0.000 | 0.000 | 0.000       | 0.000 | 0.000      | 2.5 h      |

clef v2 (best step 750 of 1019): stable, half the training time, F1 within 0.005 of v1 (better QA, worse Summary).
Clef vs Qwen3.8 v2 (both 27B): Qwen3.8 has higher precision/accuracy (fewer false alarms), Clef higher recall and Summary F1.

## Inference speed (batched eval throughput, 8 rows/batch, Unsloth path, ~700 tokens/row; not single-request latency)
| model | rows/s | ms/row |
|---|---|---|
| qwen35-0.8b / laya | ~70 | 14 |
| qwen35-2b | 56 | 18 |
| gemma4 E4B | 34.5 | 29 |
| gemma4-12b | 16.4 | 61 |
| clef / qwen38-27b | 6.5 | ~153 |

## Zero-shot baseline (same base models, not fine-tuned)
Fixed prompt (STATE + the training question/criteria + "Answer with exactly one word: SUPPORTED or HALLUCINATED"),
greedy, thinking off, vLLM 0.32 (baseline_llm.py, baseline.sh). Unparseable answers count as not flagged.
| model | zero-shot acc | zero-shot F1 | invalid | fine-tuned F1 | gain |
|---|---|---|---|---|---|
| qwen35-0.8b | 0.377 | 0.340 | 0 | 0.685 | +0.345 |
| qwen35-2b | 0.508 | 0.401 | 0 | 0.756 | +0.355 |
| gemma4 E4B | 0.677 | 0.397 | 0 | 0.816 | +0.419 |
| gemma4-12b | 0.765 | 0.688 | 17 | 0.667 (v3) | -0.021 |
| qwen38-27b | 0.824 | 0.720 | 0 | 0.834 (v2) | +0.114 |
| clef | 0.752 | 0.514 | 276 | 0.841 | +0.327 |

- Small models are below the always-SUPPORTED accuracy (~0.66) zero-shot; fine-tuning doubles their F1.
- Base Clef is a poor chat model: 10% unparseable ("HALUCINATED", explanations, repeated tokens).
- Gemma 12B zero-shot beats our fine-tuned v3: the unstable training pushed it below its own starting point.
- Per-row predictions: baseline/*.jsonl; full output: baseline/baseline_llm.txt.

## Three arms: base + prompt vs LoRA SFT (LM head) vs LoRA + classification head
SFT arm (train_sft.py): same data, LoRA r=16, LR 5e-5, warmup 100, 1.2 epochs, max seq 3072, loss on the label tokens only,
the fixed prompt of sft_prompt.py; evaluated like the zero-shot baseline (baseline_llm.py on the merged model, greedy).
| model | arm | acc | P | R | F1 | Data2txt | QA | Summary |
|---|---|---|---|---|---|---|---|---|
| Gemma 4 E4B | zero-shot | 0.677 | 0.571 | 0.304 | 0.397 | 0.490 | 0.413 | 0.028 |
| Gemma 4 E4B | LoRA SFT | 0.844 | 0.801 | 0.736 | 0.767 | 0.879 | 0.628 | 0.502 |
| Gemma 4 E4B | LoRA + head | 0.873 | 0.828 | 0.804 | 0.816 | 0.914 | 0.700 | 0.618 |
| Qwen3.8-27B | zero-shot | 0.824 | 0.813 | 0.646 | 0.720 | 0.836 | 0.599 | 0.415 |
| Qwen3.8-27B | LoRA SFT | 0.884 | 0.837 | 0.829 | 0.833 | 0.908 | 0.716 | 0.699 |
| Qwen3.8-27B | LoRA + head (v2) | 0.890 | 0.874 | 0.799 | 0.834 | 0.917 | 0.711 | 0.669 |

- Most of the gain is fine-tuning itself. The head adds +0.049 F1 on E4B (mostly recall) and nothing on 27B.
- Not fully equal: the head is calibrated on validation, SFT is plain greedy. On E4B the training settings differ
  too (head: LR 2e-4, warmup 10, 3 epochs; SFT: LR 5e-5, warmup 100, 1.2 epochs), so part of its +0.049 may be the settings.
  On 27B both used LR 5e-5 / warmup 100 (head scheduled for 3 epochs, SFT for 1.2; both keep the best eval_loss checkpoint).
- Longest test row is 2,435 tokens, so no test row is cut at 3072 in any arm.

## Response time in vLLM: LM head vs classification head (bench/latency.png)
One vLLM container per model (nightly 0.33.0rc1, GH200, bf16, prefix caching off), HTTP, RAGTruth test rows, thinking off.
Both heads return a label and P(HALLUCINATED):
- LM head: /v1/chat/completions, fixed prompt, greedy, logprobs on (P from the first token's top-20 logprobs).
- Classification head: /v1/systemone (pooling runner; native ClefFlashForJointSchema for Qwen3.5-arch,
  our plugin for Gemma: Gemma4ForJointSchema for E4B, Gemma4UnifiedForJointSchema for 12B).
Single = 200 sequential requests; batch = 1000 requests, 64 in flight. Acc/AUROC on the 1000 batch rows.
| model | head | single mean | single p95 | batch rows/s | batch mean | in tok | out tok | acc | AUROC | mean conf |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | LM (base*) | 46 ms | 54 ms | 225 | 281 ms | 866 | 4.8 | 0.39* | 0.39* | 0.68 |
| Qwen3.5-0.8B | classifier | 37 ms | 44 ms | 104 | 595 ms | 946 | 0 | 0.79 | 0.84 | 0.77 |
| Qwen3.5-2B | LM (base*) | 45 ms | 54 ms | 190 | 332 ms | 866 | 4.4 | 0.53* | 0.50* | 0.62 |
| Qwen3.5-2B | classifier | 37 ms | 43 ms | 104 | 600 ms | 946 | 0 | 0.82 | 0.90 | 0.80 |
| Gemma 4 E4B | LM (SFT) | 46 ms | 58 ms | 77 | 825 ms | 859 | 3.7 | 0.84 | 0.91 | 0.85 |
| Gemma 4 E4B | classifier | 36 ms | 39 ms | 62 | 1011 ms | 938 | 0 | 0.88 | 0.93 | 0.84 |
| Gemma 4 12B | LM (base*) | 72 ms | 98 ms | 30 | 2107 ms | 863 | 3.8 | 0.77* | 0.84* | 0.98 |
| Gemma 4 12B | classifier (v3) | 46 ms | 69 ms | 26 | 2370 ms | 942 | 0 | 0.78 | 0.86 | 0.76 |
| Qwen3.8-27B | LM (SFT) | 154 ms | 213 ms | 13.9 | 4567 ms | 866 | 4.1 | 0.87 | 0.95 | 0.86 |
| Qwen3.8-27B | classifier (v2) | 94 ms | 143 ms | 12.5 | 4978 ms | 946 | 0 | 0.89 | 0.95 | 0.85 |
| Clef | classifier | 95 ms | 143 ms | 12.5 | 4986 ms | 946 | 0 | 0.89 | 0.95 | 0.86 |
\* no SFT run: LM head timed on the base model (same compute as a merged SFT model); acc/AUROC are zero-shot.

- Single request: the classifier is faster everywhere (one forward pass, no decode steps): -22% on E4B, -36% on 12B,
  -39% on 27B. Asking the LM head for logprobs costs ~5 ms per request on the small models.
- Batch: the LM head has higher throughput. On the small Qwens the classifier is flat at ~104 rows/s for 0.8B and 2B,
  so the pooling/head path is the bottleneck there, not the backbone (not profiled).
- AUROC (threshold-free, so calibration does not help the classifier here): head > SFT on E4B (0.934 vs 0.908),
  equal on 27B (0.948 both). Base Gemma 12B is overconfident (mean conf 0.98 at acc 0.77).
- The classifier prompt is ~80 tokens longer (the schema JSON).
- Raw results: bench/bench_latency.jsonl, per-row label + probability: bench/preds/.

## Stability
- LR 2e-4 with warmup 10 collapsed qwen38-27b (learned to loss 0.33 by step 250, then blew up) and gemma4-12b (grad_norm ~300, then dead
  at loss 0.69 = predicts SUPPORTED for everything). LR 5e-5 + warmup 100 fixed Qwen3.8 completely (grad_norm 3-4 throughout).
- gemma4-12b also had a prompt bug: its template adds an empty thought block (`<|channel>thought\n<channel|>`) after `<|turn>model\n`,
  which gemma_template.py (written for E4B) left out. Fixed: the suffix is now read from each model's own template (E4B unchanged).
  Even with both fixes Gemma 12B still destabilised after step 500 (grad_norm avg 100+); v3 is the step-500 checkpoint.
- Every run peaked between steps 500 and 1500 (1 epoch = 849 steps), then overfit: ~1.2 epochs is enough.
- qwen35-0.8b and laya almost never flag Summary hallucinations (recall 0.005 / 0.029).

## External reference: Jev (zero-shot, API)
Jev (jev-1.14.0) via TypeSafe's System One API, one yes/no question per row (same wording as the zero-shot prompt),
P(HALLUCINATED) from the API (`eval_jev.py`, output `bench/jev_eval.txt`, per-row `bench/preds/jev.jsonl`).
| threshold | acc | P | R | F1 | Data2txt | QA | Summary |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.737 | 0.577 | 0.919 | 0.709 | 0.832 | 0.497 | 0.625 |
| 0.7* | 0.826 | 0.722 | 0.815 | 0.766 | | | |

AUROC 0.900 on the full test set, 0.901 on the 1,000 benchmark rows (fine-tuned 2B classifier: 0.90, E4B: 0.93, 27B: 0.95).
\* threshold picked on test: sensitivity check only. Jev over-flags (QA precision 0.340); latency not compared (internet API).
