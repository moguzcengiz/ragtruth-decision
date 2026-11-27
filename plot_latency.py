# Response time chart from bench_latency.jsonl (last row per model wins): LM head vs classification head.
import json
import matplotlib.pyplot as plt

rows = {}
for l in open("bench/bench_latency.jsonl"):
    r = json.loads(l); rows[r["model"]] = r
# (label, LM head run, classification head run); * = base model timing (no SFT run, same architecture/compute)
MODELS = [("Qwen3.5-0.8B*", "Qwen3.5-0.8B", "qwen35-0.8b-ragtruth-merged"),
          ("Qwen3.5-2B*", "Qwen3.5-2B", "qwen35-2b-ragtruth-merged"),
          ("Gemma 4 E4B", "gemma4-ragtruth-sft-merged", "gemma4-ragtruth-merged-vllm"),
          ("Gemma 4 12B*", "gemma-4-12B-it", "gemma4-12b-ragtruth-v3-merged-vllm"),
          ("Qwen3.8-27B", "qwen38-27b-ragtruth-sft-merged", "qwen38-27b-ragtruth-v2-merged")]
SERIES = [("LM head (generates label)", 1, "#2a78d6"), ("Classification head", 2, "#eb6834")]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"

fig, axes = plt.subplots(1, 3, figsize = (17, 4.8), facecolor = "#fcfcfb")
panels = [("Single request: mean latency (ms, lower is better)", lambda r: r["single"]["mean_ms"], "{:.0f}"),
          ("Batch, 64 concurrent: throughput (rows/s, higher is better)", lambda r: r["batch"]["rows_per_s"], "{:.0f}"),
          ("AUROC from P(HALLUCINATED), 1000 rows (higher is better)", lambda r: r["batch"]["auroc"], "{:.2f}")]
w = 0.36
for ax, (title, get, fmt) in zip(axes, panels):
    ax.set_facecolor("#fcfcfb")
    for si, (name, col, color) in enumerate(SERIES):
        for i, m in enumerate(MODELS):
            if m[col] is None:
                continue
            v = get(rows[m[col]])
            x = i + (si - 0.5) * (w + 0.04)
            ax.bar(x, v, w, color = color, label = name if i == 2 else None, zorder = 2)
            ax.text(x, v, fmt.format(v), ha = "center", va = "bottom", fontsize = 8.5, color = INK)
    ax.set_xticks(range(len(MODELS)), [m[0] for m in MODELS], fontsize = 9, color = INK)
    ax.set_title(title, fontsize = 10.5, color = INK, loc = "left")
    ax.grid(axis = "y", color = GRID, zorder = 0)
    ax.tick_params(colors = MUTED, length = 0)
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].legend(frameon = False, fontsize = 9, labelcolor = INK, loc = "upper left")
fig.text(0.01, 0.01, "vLLM nightly 0.33.0rc1, GH200, bf16, prefix caching off, RAGTruth test rows (~850-950 input tokens). "
         "Both heads return label + probability (LM head: first-token logprobs), thinking off. "
         "* LM head on the base model: same compute as a merged SFT model, but its AUROC is zero-shot.",
         fontsize = 8, color = MUTED)
fig.tight_layout(rect = (0, 0.04, 1, 1))
fig.savefig("bench/latency.png", dpi = 160)
