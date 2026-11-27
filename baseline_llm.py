# RAGTruth test with one fixed prompt (sft_prompt.py), greedy, thinking off: base LLMs zero-shot, or the
# merged LoRA SFT models. Same metrics as eval_ragtruth.py (acc / P / R / F1 for HALLUCINATED, overall and per task).
# Run inside the vLLM docker image: python3 baseline_llm.py <hf model id or local dir> [n_rows]
# MAX_TOKENS=3072 cuts long prompts like the fine-tuned models see them (0 => full prompt).
import json, os, re, sys, time
from vllm import LLM, SamplingParams, TokensPrompt
import sft_prompt

MODEL = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 0
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "0"))

rows = [json.loads(l) for l in open("data/ragtruth/test.jsonl")]
rows = rows[:N] if N else rows

def parse(text):
    m = re.search(r"SUPPORTED|HALLUCINATED", text.upper())
    return m.group(0) if m else None

mm = {"image": 0, "audio": 0} if "gemma" in MODEL.lower() else {"image": 0, "video": 0}
llm = LLM(MODEL, max_model_len = 16384, gpu_memory_utilization = 0.85, max_num_seqs = 256, limit_mm_per_prompt = mm, seed = 0)
tok = llm.get_tokenizer()
prompts = [TokensPrompt(prompt_token_ids = tok(sft_prompt.render(tok, r, MAX_TOKENS), add_special_tokens = False).input_ids)
           for r in rows]
t = time.time()
outs = llm.generate(prompts, SamplingParams(temperature = 0, max_tokens = 8))
secs = time.time() - t

preds = [parse(o.outputs[0].text) for o in outs]
golds = [json.loads(r["gold"])["hallucination"] for r in rows]
name = os.path.basename(MODEL.rstrip("/")) + (f"@{MAX_TOKENS}" if MAX_TOKENS else "")
with open(f"baseline/{name}.jsonl", "w") as f:
    for r, o, p in zip(rows, outs, preds):
        f.write(json.dumps({"id": r["id"], "task_type": r["task_type"], "raw": o.outputs[0].text, "pred": p}) + "\n")

def report(split, idx):
    g = [golds[i] == "HALLUCINATED" for i in idx]
    p = [preds[i] == "HALLUCINATED" for i in idx]  # unparseable counts as not flagged
    tp = sum(a and b for a, b in zip(g, p))
    acc = sum(a == b for a, b in zip(g, p)) / len(idx)
    prec = tp / max(sum(p), 1); rec = tp / max(sum(g), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return f"test       {split:9} n={len(idx):4} acc={acc:.3f} P={prec:.3f} R={rec:.3f} F1={f1:.3f}"

lines = [f"### {name} invalid={preds.count(None)} rows/s={len(rows) / secs:.1f}", report("ALL", range(len(rows)))]
for task in sorted({r["task_type"] for r in rows}):
    lines.append(report(task, [i for i, r in enumerate(rows) if r["task_type"] == task]))
print("\n".join(lines))
with open("baseline/baseline_llm.txt", "a") as f:
    f.write("\n".join(lines) + "\n\n")
