# Response time of one model served by vLLM, over HTTP, on RAGTruth test rows:
#   single: one request at a time (latency mean / p50 / p95)
#   batch:  CONC requests in flight at once (throughput and per-request latency under load)
# sft  -> /v1/chat/completions with the fixed prompt (sft_prompt.py), greedy, max_tokens 8, thinking off
# head -> /v1/systemone (classification head, pooling runner)
# Both return a label and P(HALLUCINATED) (LM head: from the first token's logprobs), so accuracy, AUROC and confidence
# are reported for both; accuracy also checks that the served model matches the offline eval.
# python3 bench_latency.py URL sft|head MODEL_NAME [--single 200] [--batch 1000] [--conc 64]
import argparse, json, math, random, re, statistics, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import sft_prompt

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("kind", choices = ["sft", "head"]); ap.add_argument("model")
ap.add_argument("--single", type = int, default = 200)
ap.add_argument("--batch", type = int, default = 1000)
ap.add_argument("--conc", type = int, default = 64)
args = ap.parse_args()

rows = [json.loads(l) for l in open("data/ragtruth/test.jsonl")]
random.Random(0).shuffle(rows)  # mix the three tasks


LABELS = ("SUPPORTED", "HALLUCINATED")


def request(r):
    q = json.loads(r["questions"])["hallucination"]
    if args.kind == "sft":
        content = sft_prompt.PROMPT.format(state = r["state"], instructions = q["instructions"], **q["criteria"])
        return "/v1/chat/completions", {"model": args.model, "messages": [{"role": "user", "content": content}],
                                        "max_tokens": 8, "temperature": 0, "logprobs": True, "top_logprobs": 20,
                                        "chat_template_kwargs": {"enable_thinking": False}}
    # /v1/systemone takes the training format as is (/v1/decisions answers 501 for these checkpoints)
    return "/v1/systemone", {"model": args.model, "state": r["state"], "questions": json.loads(r["questions"]),
                             "chat_template_kwargs": {"enable_thinking": False}}


def lm_p_hallucinated(choice):
    """P(HALLUCINATED) from the first generated token: probability mass of the top tokens that start each label,
    renormalised over the two labels. None if neither label is among them."""
    mass = dict.fromkeys(LABELS, 0.0)
    for t in choice["logprobs"]["content"][0]["top_logprobs"]:
        tok = t["token"].strip().upper()
        for label in LABELS:
            if tok and label.startswith(tok):
                mass[label] += math.exp(t["logprob"])
    total = sum(mass.values())
    return mass["HALLUCINATED"] / total if total else None


def call(r):
    path, body = request(r)
    req = urllib.request.Request(args.url + path, json.dumps(body).encode(), {"content-type": "application/json"})
    t = time.perf_counter()
    resp = json.load(urllib.request.urlopen(req, timeout = 600))
    ms = (time.perf_counter() - t) * 1000
    if args.kind == "sft":
        choice = resp["choices"][0]
        m = re.search(r"SUPPORTED|HALLUCINATED", (choice["message"]["content"] or "").upper())
        pred, p_h = (m.group(0) if m else None), lm_p_hallucinated(choice)
        tokens = (resp["usage"]["prompt_tokens"], resp["usage"]["completion_tokens"])
    else:
        a = resp["answers"]["hallucination"]
        pred, p_h = a["choice"], a["probabilities"]["HALLUCINATED"]
        tokens = (resp["usage"]["input_tokens"], resp["usage"]["output_tokens"])
    gold = json.loads(r["gold"])["hallucination"]
    return {"id": r["id"], "task_type": r["task_type"], "gold": gold, "pred": pred, "p_hallucinated": p_h,
            "ms": ms, "in_tokens": tokens[0], "out_tokens": tokens[1]}


def auroc(res):
    """P(score of a random HALLUCINATED row > a random SUPPORTED row); threshold-free, comparable across heads."""
    pos = [x["p_hallucinated"] for x in res if x["gold"] == "HALLUCINATED" and x["p_hallucinated"] is not None]
    neg = [x["p_hallucinated"] for x in res if x["gold"] == "SUPPORTED" and x["p_hallucinated"] is not None]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)  # ponytail: O(n^2), fine for 1000 rows
    return round(wins / (len(pos) * len(neg)), 3) if pos and neg else None


def stats(res):
    ms = sorted(x["ms"] for x in res)
    conf = [max(x["p_hallucinated"], 1 - x["p_hallucinated"]) for x in res if x["p_hallucinated"] is not None]
    return {"mean_ms": round(statistics.mean(ms), 1), "p50_ms": round(ms[len(ms) // 2], 1),
            "p95_ms": round(ms[int(len(ms) * 0.95)], 1),
            "acc": round(sum(x["pred"] == x["gold"] for x in res) / len(res), 3),
            "auroc": auroc(res), "mean_conf": round(statistics.mean(conf), 3) if conf else None,
            "no_prob": len(res) - len(conf),
            "in_tokens": round(statistics.mean(x["in_tokens"] for x in res)),
            "out_tokens": round(statistics.mean(x["out_tokens"] for x in res), 2)}


for r in rows[:5]:  # warm-up (CUDA graphs, prefix cache misses aside)
    call(r)
single = stats([call(r) for r in rows[:args.single]])
t = time.perf_counter()
with ThreadPoolExecutor(args.conc) as pool:
    batch_results = list(pool.map(call, rows[:args.batch]))
secs = time.perf_counter() - t
batch = stats(batch_results) | {"rows_per_s": round(len(batch_results) / secs, 1), "conc": args.conc,
                                "in_tokens_per_s": round(sum(x["in_tokens"] for x in batch_results) / secs)}
with open(f"bench/preds/{args.model}.preds.jsonl", "w") as f:  # per-row label + probability, for later analysis
    f.writelines(json.dumps(x) + "\n" for x in batch_results)
out = {"model": args.model, "kind": args.kind, "single": single, "batch": batch}
print(json.dumps(out))
with open("bench/bench_latency.jsonl", "a") as f:
    f.write(json.dumps(out) + "\n")
