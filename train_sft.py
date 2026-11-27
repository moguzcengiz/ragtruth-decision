# LoRA SFT arm: same data and LoRA as the decision models (train.py; schedule = their stable LR 5e-5 / warmup 100), but the label is generated
# by the LM head from the fixed prompt in sft_prompt.py. Loss only on the label tokens.
import json, os
from unsloth import FastModel, is_bfloat16_supported
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
import sft_prompt

env = os.environ.get
MODEL = env("MODEL", "google/gemma-4-E4B-it")
OUT = env("OUT", "gemma4-ragtruth-sft")
MAX_SEQ = int(env("MAX_SEQ", "3072"))
LR = float(env("LR", "5e-5"))
WARMUP = int(env("WARMUP", "100"))
EPOCHS = float(env("EPOCHS", "1.2"))
MAX_STEPS = int(env("MAX_STEPS", "-1"))
BATCH = int(env("BATCH", "4"))
GA = int(env("GA", "4"))
EVAL_STEPS = int(env("EVAL_STEPS", "250"))
N_ROWS = int(env("N_ROWS", "0"))  # train/val subset for smoke tests, 0 => all

model, processor = FastModel.from_pretrained(MODEL, max_seq_length = MAX_SEQ, load_in_4bit = False)
tok = getattr(processor, "tokenizer", processor)
model = FastModel.get_peft_model(
    model,
    finetune_vision_layers = False,
    r = 16,
    lora_alpha = 16,
    lora_dropout = 0,
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

def load(split):
    rows = [json.loads(l) for l in open(f"data/ragtruth/{split}.jsonl")]
    items = []
    for r in rows[:N_ROWS] if N_ROWS else rows:
        p = tok(sft_prompt.render(tok, r, MAX_SEQ - 8), add_special_tokens = False).input_ids
        c = tok(sft_prompt.completion(tok, json.loads(r["gold"])["hallucination"]), add_special_tokens = False).input_ids
        items.append({"input_ids": p + c, "completion_mask": [0] * len(p) + [1] * len(c)})
    return Dataset.from_list(items)

train_ds, eval_ds = load("train"), load("validation")
print(f"{len(train_ds)} training rows, {len(eval_ds)} held out")

trainer = SFTTrainer(
    model = model,
    processing_class = tok,
    train_dataset = train_ds,
    eval_dataset = eval_ds,
    args = SFTConfig(
        max_length = MAX_SEQ,
        completion_only_loss = True,
        per_device_train_batch_size = BATCH,
        per_device_eval_batch_size = BATCH,
        gradient_accumulation_steps = GA,
        warmup_steps = WARMUP,
        num_train_epochs = EPOCHS,
        max_steps = MAX_STEPS,
        learning_rate = LR,
        lr_scheduler_type = "cosine",
        weight_decay = 0.01,
        bf16 = is_bfloat16_supported(),
        fp16 = not is_bfloat16_supported(),
        eval_strategy = "steps",
        eval_steps = EVAL_STEPS,
        save_steps = EVAL_STEPS,
        save_total_limit = 2,
        load_best_model_at_end = True,
        metric_for_best_model = "eval_loss",
        logging_steps = 1,
        output_dir = f"outputs/{OUT}",
        report_to = "none",
        seed = 3407,
    ),
)
trainer.train()
print(f"best eval_loss {trainer.state.best_metric} at {trainer.state.best_model_checkpoint}")
model.save_pretrained(OUT)
processor.save_pretrained(OUT)
model.save_pretrained_merged(OUT + "-merged", processor, save_method = "merged_16bit")  # vLLM evaluates this
