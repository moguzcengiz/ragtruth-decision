# RAGTruth test with the original Jev (TypeSafe System One) via API: one Noul question, P(HALLUCINATED) per row.
# Run: TYPESAFE_API_KEY=... .venv/bin/python eval_jev.py [n_rows] [model]   (resumes from bench/preds/jev.jsonl)
import asyncio, json, os, sys
from typesafe_sdk import AsyncTypeSafeClient, Noul, NoulCriteria

N = int(sys.argv[1]) if len(sys.argv) > 1 else 0
MODEL = sys.argv[2] if len(sys.argv) > 2 else "jev-latest"
OUT = "bench/preds/jev.jsonl"
CONC = 16

Q = Noul(
    instructions="Does the RESPONSE contain any claim that contradicts the SOURCE CONTEXT or is not supported by it?",
    criteria=NoulCriteria(
        true="the response contains at least one claim that conflicts with, or is not supported by, the source context",
        false="every claim in the response is backed by the source context",
    ),
)

rows = [json.loads(l) for l in open("data/ragtruth/test.jsonl")]
rows = rows[:N] if N else rows
done = {json.loads(l)["id"] for l in open(OUT)} if os.path.exists(OUT) else set()
todo = [r for r in rows if r["id"] not in done]


async def main():
    sem = asyncio.Semaphore(CONC)
    with open(OUT, "a") as f:
      async with AsyncTypeSafeClient() as client:
          async def one(r):
              async with sem:
                  resp = await client.system_one(model=MODEL, state=r["state"], questions={"h": Q})
              f.write(json.dumps({"id": r["id"], "task_type": r["task_type"], "p": resp.answers["h"].noul, "model": resp.model}) + "\n")
              f.flush()
          await asyncio.gather(*(one(r) for r in todo))

os.makedirs("bench/preds", exist_ok=True)
if todo:
    asyncio.run(main())

# metrics (same as eval_ragtruth.py / baseline_llm.py: acc / P / R / F1 for HALLUCINATED)
pred = {j["id"]: j["p"] for j in map(json.loads, open(OUT))}
rows = [r for r in rows if r["id"] in pred]
gold = {r["id"]: json.loads(r["gold"])["hallucination"] == "HALLUCINATED" for r in rows}


def report(name, rs, th):
    g = [gold[r["id"]] for r in rs]; p = [pred[r["id"]] > th for r in rs]
    tp = sum(a and b for a, b in zip(g, p))
    P = tp / max(sum(p), 1); R = tp / max(sum(g), 1)
    return f"{name:9} n={len(rs):4} th={th:.2f} acc={sum(a == b for a, b in zip(g, p)) / len(rs):.3f} P={P:.3f} R={R:.3f} F1={2 * P * R / max(P + R, 1e-9):.3f}"


def auroc(rs):  # rank-sum, ties averaged
    s = sorted((pred[r["id"]], gold[r["id"]]) for r in rs)
    pos = sum(g for _, g in s); neg = len(s) - pos
    rank = {}
    for i, (v, _) in enumerate(s):
        rank.setdefault(v, []).append(i + 1)
    return (sum(sum(rank[v]) / len(rank[v]) for v, g in s if g) - pos * (pos + 1) / 2) / (pos * neg)


print(f"### Jev ({MODEL}) rows={len(rows)} AUROC={auroc(rows):.3f}")
for th in (0.5, 0.3, 0.7):
    print(report("ALL", rows, th))
for t in sorted({r["task_type"] for r in rows}):
    print(report(t, [r for r in rows if r["task_type"] == t], 0.5))
