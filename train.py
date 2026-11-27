# https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth
import os
from unsloth import FastDecisionModel, DecisionTrainer, is_bfloat16_supported
from datasets import load_dataset
from transformers import TrainerCallback, TrainingArguments

env = os.environ.get
MODEL = env("MODEL", "google/gemma-4-E4B-it")
LOAD_4BIT = env("LOAD_4BIT", "0") == "1"  # GPU bossa bf16 LoRA daha hizli
DATA_DIR = env("DATA_DIR", "data/ragtruth")  # bos => LocalLLaMA/typed-decisions
MAX_STEPS = int(env("MAX_STEPS", "-1"))  # -1 => use EPOCHS
EPOCHS = float(env("EPOCHS", "1"))
LR = float(env("LR", "2e-4"))
BATCH = int(env("BATCH", "8"))
GA = int(env("GA", "2"))
MAX_SEQ = int(env("MAX_SEQ", "2048"))
N_ROWS = int(env("N_ROWS", "0"))  # train subset, 0 => tumu
N_EVAL = int(env("N_EVAL", "2000"))  # eval/calibrate ve test subset
OUT = env("OUT", "gemma4-ragtruth")
EVAL_STEPS = int(env("EVAL_STEPS", "500"))  # eval + best-model check every N steps
WARMUP = int(env("WARMUP", "10"))  # 10 diverged on 12B/27B fresh heads at LR 2e-4
BEST = f"outputs/{OUT}/best"
FINISH = env("FINISH", "0") == "1"  # skip training: calibrate + save + test from BEST (e.g. after a crash at the end)
GEMMA_TEMPLATE = env("GEMMA_TEMPLATE", "1" if "gemma" in MODEL.lower() else "0") == "1"

if GEMMA_TEMPLATE:
    import gemma_template
    gemma_template.apply()

def subset(ds, n):
    return ds.shuffle(seed = 3407).select(range(min(n, len(ds)))) if n else ds

if DATA_DIR:
    files = {s: f"{DATA_DIR}/{s}.jsonl" for s in ("train", "validation", "test")}
    raw = load_dataset("json", data_files = files)
    train_ds, eval_ds, test_ds = raw["train"], raw["validation"], raw["test"]
else:
    train_ds = load_dataset("LocalLLaMA/typed-decisions", "all", split = "train")
    test_ds = load_dataset("LocalLLaMA/typed-decisions", "all", split = "test")
    eval_ds = None

model, tokenizer = FastDecisionModel.from_pretrained(
    model_name = BEST if FINISH else MODEL,
    max_seq_length = MAX_SEQ,
    load_in_4bit = LOAD_4BIT,
)

if not FINISH:
    model = FastDecisionModel.get_peft_model(
        model,
        r = 16,
        lora_alpha = 16,
        lora_dropout = 0,
        use_gradient_checkpointing = "unsloth",
        random_state = 3407,
    )

train_items, report = FastDecisionModel.build_dataset(subset(train_ds, N_ROWS), tokenizer, model)
print(f"Skipped {report['skipped']} of {report['total']} decisions")
if eval_ds is None:
    train_items, eval_items = FastDecisionModel.split_holdout(train_items, seed = 3407)
else:
    eval_items, _ = FastDecisionModel.build_dataset(subset(eval_ds, N_EVAL), tokenizer, model)
print(f"{len(train_items)} training rows, {len(eval_items)} held out")

def save(model, path):
    # Clef: LoRA + head. Laya has no adapter-only save (its loader rejects adapter folders), so merged.
    (model.save_pretrained if hasattr(model, "save_pretrained") else model.save_pretrained_merged)(path)

if not FINISH:
    class SaveBest(TrainerCallback):
        # Saves LoRA + head whenever eval_loss improves. (HF load_best_model_at_end doesn't know the decision head.)
        best, step = float("inf"), None

        def on_evaluate(self, args, state, control, metrics = None, **kwargs):
            loss = (metrics or {}).get("eval_loss")
            if loss is not None and loss < self.best:
                self.best, self.step = loss, state.global_step
                save(model, BEST)
                print(f"best eval_loss {loss:.4f} at step {state.global_step} -> {BEST}")

    save_best = SaveBest()
    trainer = DecisionTrainer(
        model = model,
        processing_class = tokenizer,
        train_dataset = train_items,
        eval_dataset = eval_items,
        args = TrainingArguments(
            per_device_train_batch_size = BATCH,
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
            logging_steps = 1,
            save_steps = 500,
            save_total_limit = 3,
            output_dir = f"outputs/{OUT}",
            report_to = "none",
            seed = 3407,
        ),
        callbacks = [save_best],
    )
    trainer.train()
    if trainer.state.global_step != save_best.step:
        trainer.evaluate()  # the last step counts too
    if save_best.step != trainer.state.global_step:
        print(f"reloading best (step {save_best.step}, eval_loss {save_best.best:.4f}) over last step {trainer.state.global_step}")
        del trainer, model  # free the trained copy first: two 27B models do not fit on one GPU
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()
        print(f"GPU allocated before reload: {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
        model, tokenizer = FastDecisionModel.from_pretrained(BEST, max_seq_length = MAX_SEQ, load_in_4bit = LOAD_4BIT)

print("calibrate:", FastDecisionModel.calibrate(model, tokenizer, eval_items))

save(model, OUT)
model.save_pretrained_merged(OUT + "-merged")

test_items, _ = FastDecisionModel.build_dataset(subset(test_ds, N_EVAL), tokenizer, model)
print("test:", FastDecisionModel.evaluate(model, tokenizer, test_items))
