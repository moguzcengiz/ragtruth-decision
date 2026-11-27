# Fixed prompt shared by the zero-shot baseline (baseline_llm.py) and the LoRA SFT arm (train_sft.py).
import json

PROMPT = """{state}

QUESTION:
{instructions}
SUPPORTED: {SUPPORTED}
HALLUCINATED: {HALLUCINATED}

Answer with exactly one word: SUPPORTED or HALLUCINATED."""


def _chat(tok, state, q):
    msg = [{"role": "user", "content": PROMPT.format(state = state, instructions = q["instructions"], **q["criteria"])}]
    return tok.apply_chat_template(msg, tokenize = False, add_generation_prompt = True, enable_thinking = False)


def render(tok, r, max_tokens = 0):
    """Chat-formatted prompt, thinking off. Over max_tokens the end of the state (the source context tail)
    is cut, like the decision models do."""
    q = json.loads(r["questions"])["hallucination"]
    p = _chat(tok, r["state"], q)
    excess = len(tok(p, add_special_tokens = False).input_ids) - max_tokens if max_tokens else 0
    if excess > 0:
        ids = tok(r["state"], add_special_tokens = False).input_ids
        p = _chat(tok, tok.decode(ids[: len(ids) - excess - 16]), q)  # margin: re-tokenizing can shift a few tokens
    return p


def completion(tok, label):
    """What the template puts after the generation prompt for an assistant answer, e.g. 'HALLUCINATED<|im_end|>\\n'."""
    u = [{"role": "user", "content": "x"}]
    p = tok.apply_chat_template(u, tokenize = False, add_generation_prompt = True, enable_thinking = False)
    f = tok.apply_chat_template(u + [{"role": "assistant", "content": label}], tokenize = False, enable_thinking = False)
    assert f.startswith(p), (p, f)
    return f[len(p):]


if __name__ == "__main__":
    import sys
    from transformers import AutoTokenizer
    rows = [json.loads(l) for l in open("data/ragtruth/test.jsonl")]
    long = max(rows, key = lambda r: len(r["state"]))
    for name in sys.argv[1:] or ["google/gemma-4-E4B-it"]:
        tok = AutoTokenizer.from_pretrained(name)
        p = render(tok, long, 2000)
        n = len(tok(p, add_special_tokens = False).input_ids)
        assert 1900 < n <= 2000, n
        assert p.startswith(render(tok, long)[:500]) and "Answer with exactly one word" in p
        assert completion(tok, "SUPPORTED").startswith("SUPPORTED")
        print(f"OK {name}: {n} tokens, completion {completion(tok, 'HALLUCINATED')!r}")
