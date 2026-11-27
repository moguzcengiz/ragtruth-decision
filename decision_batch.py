"""Batched Unsloth decision-model inference for eval_ragtruth.py: load() + make_decide()."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # gemma_template.py


def load(model_dir: str):
    """FastDecisionModel exactly as train.py builds it, plus gemma_template when the base is Gemma."""
    config = json.loads((Path(model_dir) / "unsloth_decision_config.json").read_text())
    base = str(config.get("base_model", model_dir))
    use_gemma = os.environ.get("GEMMA_TEMPLATE", "1" if "gemma" in base.lower() else "0") == "1"
    if use_gemma:  # must match train.py: patches Clef's encode_record prompt to Gemma turns + <bos>
        import gemma_template
        gemma_template.apply()
    from unsloth import FastDecisionModel

    model, tokenizer = FastDecisionModel.from_pretrained(model_name=model_dir)
    FastDecisionModel.for_inference(model)
    print(f"loaded {model_dir} (base {base}, gemma_template={use_gemma})", flush=True)
    return model, tokenizer


def make_decide(model, tokenizer, max_batch_tokens: int):
    """Batched version of unsloth.models.decision._clef_decide (what FastDecisionModel.predict runs):
    same encode_record, max_length, autocast, served temperatures and SystemOne answers."""
    import torch
    from unsloth.models._decision_common import (
        CLEF_MAX_LEN, CLEF_SERVE_MAX_LEN, QUESTION_TYPES, _clef_question, _parsed, _served_temperatures,
    )
    from unsloth.models.clef import collate_records, encode_record, systemone_answer
    from unsloth.models.decision import _clef_amp_dtype

    processor = tokenizer if hasattr(tokenizer, "tokenizer") else None
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    # predict(): read up to CLEF_SERVE_MAX_LEN tokens, like serving, even past the training cut.
    max_length = max(int(model.decision_config.get("max_len", CLEF_MAX_LEN)), CLEF_SERVE_MAX_LEN)
    device = next(model.parameters()).device
    amp_dtype = _clef_amp_dtype(model, device)

    @torch.no_grad()
    def forward(encoded):
        batch = collate_records(encoded, text_tokenizer.pad_token_id, device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, _ = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                              records=batch["records"], **batch["media"])
        return logits.float().cpu()

    def decide(requests: list) -> list:
        results, ready = [None] * len(requests), []
        for i, (state, questions) in enumerate(requests):
            try:
                questions = {str(k): _clef_question(q) for k, q in questions.items()}
                record = encode_record(text_tokenizer, {"state": _parsed(state), "questions": questions},
                                       max_length=max_length, processor=processor)
                ready.append((i, questions, record))
            except (TypeError, ValueError, KeyError) as e:
                results[i] = {"error": f"bad request: {e}", "status": 400}
        ready.sort(key=lambda r: len(r[2].input_ids))  # less padding per sub-batch
        start = 0
        while start < len(ready):  # sub-batches under the padded-token budget
            end = start + 1
            while end < len(ready) and len(ready[end][2].input_ids) * (end + 1 - start) <= max_batch_tokens:
                end += 1
            chunk = ready[start:end]
            logits = forward([r[2] for r in chunk])
            row = 0
            for i, questions, record in chunk:
                rows = [logits[row + j, : len(q.option_ids)] for j, q in enumerate(record.questions)]
                row += len(record.questions)
                scales = _served_temperatures(model.decision_config, rows, [
                    {"qtype": QUESTION_TYPES.index(questions[q.question_id]["type"])} for q in record.questions])
                answers = {}
                for q, z, scale in zip(record.questions, rows, scales):
                    probabilities = dict(zip(q.option_ids, (z / scale).softmax(-1).tolist()))
                    answers[q.question_id] = systemone_answer(questions[q.question_id], probabilities)
                results[i] = {"answers": answers, "input_tokens": len(record.input_ids)}
            start = end
        return results

    return decide
