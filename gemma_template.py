# Unsloth's Clef encoder hardcodes a Qwen ChatML prompt and no <bos>. For Gemma that means the
# turn markers become plain text and the BOS attention sink is missing. This rewrites the two
# fixed strings into Gemma 4's own chat format. Spans are computed from token lengths, so they stay valid.
# Must be applied identically at train and serve time.


def _model_turn(tokenizer):
    """What the model's own template puts after '<|turn>model\\n' with thinking off: '' on E4B,
    an empty thought block ('<|channel>thought\\n<channel|>') on 12B/31B."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    if not hasattr(tok, "_gemma_model_turn"):
        native = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize = False,
                                         add_generation_prompt = True, enable_thinking = False)
        tok._gemma_model_turn = native.split("<|turn>model\n", 1)[1]
    return tok._gemma_model_turn


def apply(jsm=None):
    """Patch a joint_schema_model module (default: Unsloth's vendored copy); returns it."""
    if jsm is None:
        import unsloth._vendor.clef.joint_schema_model as jsm
    if getattr(jsm._tokens, "_gemma", False):
        return jsm
    head = f"<|im_start|>system\n{jsm.SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n"
    tail = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"
    original = jsm._tokens
    def _tokens(tokenizer, text):
        if text == head:
            text = f"<bos><|turn>system\n{jsm.SYSTEM_PROMPT}<turn|>\n<|turn>user\nSTATE:\n"
        elif text == tail:
            text = f"\n<turn|>\n<|turn>model\n{_model_turn(tokenizer)}JOINT SCHEMA DECISIONS:"
        return original(tokenizer, text)
    _tokens._gemma = True
    jsm._tokens = _tokens
    return jsm

if __name__ == "__main__":
    import sys
    from transformers import AutoTokenizer
    record = {"state": "hello", "questions": {"verdict": {"type": "choice", "instructions": "safe?",
              "criteria": {"SAFE": "ok", "UNSAFE": "bad"}}}}
    jsm = apply()
    for name in sys.argv[1:] or ["google/gemma-4-E4B-it"]:
        tok = AutoTokenizer.from_pretrained(name)
        native = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize = False,
                                         add_generation_prompt = True, enable_thinking = False)
        enc = jsm.encode_record(tok, record)
        text = tok.decode(enc.input_ids)
        assert enc.input_ids[0] == tok.bos_token_id, text[:40]
        assert "im_start" not in text, text
        model_turn = native.split("<|turn>model\n", 1)[1]
        assert text.endswith(f"<|turn>model\n{model_turn}JOINT SCHEMA DECISIONS:"), text[-80:]
        for start, end in enc.questions[0].option_spans:  # option spans still point at the option JSON
            assert '"option_id"' in tok.decode(enc.input_ids[start:end])
        print(f"OK {name}: ...{text[-60:]!r}")
