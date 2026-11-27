# Response-level P/R/F1 for HALLUCINATED on RAGTruth test, overall and per task type (Unsloth path, full length).
import collections, json, os, sys
import decision_batch as dw
if os.path.exists(f"{sys.argv[1]}/unsloth_decision_config.json"):  # Clef (Gemma / Qwen)
    model, tok = dw.load(sys.argv[1])
else:  # Laya
    from unsloth import FastDecisionModel
    model, tok = FastDecisionModel.from_pretrained(sys.argv[1])
    FastDecisionModel.for_inference(model)
if getattr(model, "is_clef", False):
    decide = dw.make_decide(model, tok, 32768)
else:  # Laya: make_decide is Clef-only, use Unsloth predict row by row
    from unsloth import FastDecisionModel
    decide = lambda reqs: [{"answers": FastDecisionModel.predict(model, tok, s, q)} for s, q in reqs]
split = sys.argv[2] if len(sys.argv) > 2 else "test"
rows = [json.loads(l) for l in open(f"data/ragtruth/{split}.jsonl")]
out = []
for i in range(0, len(rows), 64):
    chunk = rows[i:i + 64]
    out += decide([(r["state"], json.loads(r["questions"])) for r in chunk])
stats = collections.defaultdict(lambda: collections.Counter())
for r, o in zip(rows, out):
    gold = json.loads(r["gold"])["hallucination"] == "HALLUCINATED"
    pred = o["answers"]["hallucination"]["choice"] == "HALLUCINATED"
    for k in ("ALL", r["task_type"]):
        stats[k]["tp" if gold and pred else "fp" if pred else "fn" if gold else "tn"] += 1
for k, c in sorted(stats.items()):
    p = c["tp"] / max(c["tp"] + c["fp"], 1); rc = c["tp"] / max(c["tp"] + c["fn"], 1)
    print(f"{split:10s} {k:9s} n={sum(c.values()):4d} acc={(c['tp']+c['tn'])/sum(c.values()):.3f} P={p:.3f} R={rc:.3f} F1={2*p*rc/max(p+rc,1e-9):.3f}")
