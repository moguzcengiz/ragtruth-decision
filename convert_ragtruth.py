# wandb/RAGTruth-processed -> decision-model format (state / questions / gold) in data/ragtruth/
# Task: does the response contain a hallucination, given the source context?
import ast, hashlib, json, os, random, sys
from datasets import load_dataset

DST = "data/ragtruth"
VAL_FRACTION = 0.1

QUESTIONS = json.dumps({
    "hallucination": {
        "type": "choice",
        "instructions": "Does the RESPONSE contain any claim that contradicts the SOURCE CONTEXT or is not supported by it?",
        "criteria": {
            "SUPPORTED": "every claim in the response is backed by the source context",
            "HALLUCINATED": "the response contains at least one claim that conflicts with, or is not supported by, the source context",
        },
    },
})


def row(r):
    labels = r["hallucination_labels_processed"]
    labels = labels if isinstance(labels, dict) else ast.literal_eval(labels)
    verdict = "HALLUCINATED" if labels["evident_conflict"] or labels["baseless_info"] else "SUPPORTED"
    # Response first: Unsloth cuts the end of an over-long state, so only the context tail can be lost.
    state = f"RESPONSE TO CHECK:\n{r['output']}\n\nTASK:\n{r['query']}\n\nSOURCE CONTEXT:\n{r['context']}"
    return {"state": state, "questions": QUESTIONS, "gold": json.dumps({"hallucination": verdict}),
            "id": str(r["id"]), "task_type": r["task_type"]}


ds = load_dataset("wandb/RAGTruth-processed")
os.makedirs(DST, exist_ok=True)
# Hold out whole contexts: each context has several model responses, splitting them would leak.
group = lambda r: hashlib.sha1(r["context"].encode()).hexdigest()
contexts = sorted({group(r) for r in ds["train"]})
random.Random(3407).shuffle(contexts)
val_contexts = set(contexts[: int(len(contexts) * VAL_FRACTION)])
out = {"train": [], "validation": [], "test": [row(r) for r in ds["test"]]}
for r in ds["train"]:
    out["validation" if group(r) in val_contexts else "train"].append(row(r))
for split, rows in out.items():
    with open(f"{DST}/{split}.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    hal = sum(json.loads(x["gold"])["hallucination"] == "HALLUCINATED" for x in rows)
    print(split, len(rows), f"HALLUCINATED {hal} ({hal / len(rows):.0%})", file=sys.stderr)
