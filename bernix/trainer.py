"""CPU LoRA trainer. Structure follows Ujjainibalwal/insta-reply-bot train.py (MIT).
LoRA q/v targeting follows Aditya Wresniyandaka's retrainLLM_text_lora_peft.py.
Attribution retained; their CUDA, FP16, W&B and dataset-specific code is not used.
"""

import json
import time
from pathlib import Path

from .config import MODEL_ID, MODEL_REVISION


def read_jsonl(path: str | Path) -> list[dict[str, str]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"line {line_no}: expected a JSON object")
            if not isinstance(obj.get("input"), str) or not isinstance(
                obj.get("output"), str
            ):
                raise ValueError(f"line {line_no}: input and output must be strings")
            if not obj["input"].strip() or not obj["output"].strip():
                raise ValueError(f"line {line_no}: input and output cannot be empty")
            rows.append({"input": obj["input"], "output": obj["output"]})
    if not rows:
        raise ValueError("dataset must contain at least one example")
    return rows


def train(
    dataset_path: str, output_dir: str, max_steps: int = 5, cancelled=lambda: False,
    *, learning_rate: float = 5e-5, diagnostics: bool = False,
):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )
    import psutil
    import resource
    from transformers import TrainerCallback

    from transformers import set_seed

    set_seed(42)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    process = psutil.Process()
    rss_start = process.memory_info().rss
    started = time.monotonic()
    rows = read_jsonl(dataset_path)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    params = sum(p.numel() for p in base.parameters())
    if params >= 100_000_000:
        raise RuntimeError(f"base model has {params} parameters; required <100M")
    # LoRA q/v adapter configuration, adapted from Aditya Wresniyandaka (2025).
    model = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q", "v"],
            task_type=TaskType.SEQ_2_SEQ_LM,
        ),
    )
    if sum(p.numel() for p in model.parameters()) >= 100_000_000:
        raise RuntimeError("total model including adapter must be below 100M")
    ds = Dataset.from_list(rows)

    def tokenize(batch):
        x = tokenizer(batch["input"], max_length=128, truncation=True)
        y = tokenizer(text_target=batch["output"], max_length=128, truncation=True)
        x["labels"] = y["input_ids"]
        return x

    ds = ds.map(tokenize, batched=True, remove_columns=ds.column_names)
    target_steps = max_steps
    args = Seq2SeqTrainingArguments(
        output_dir=str(Path(output_dir) / "tmp"),
        max_steps=target_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=learning_rate,
        logging_steps=1,
        eval_strategy="no",
        save_strategy="no",
        fp16=False,
        bf16=False,
        report_to="none",
        use_cpu=True,
        dataloader_num_workers=0,
        optim="adamw_torch",
    )

    checks = {}
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    if diagnostics:
        short = tokenizer(text_target="Done.")["input_ids"]
        long = tokenizer(text_target="Morgan will send the revised project brief by Friday.")["input_ids"]
        features = [dict(input_ids=ds[0]["input_ids"], labels=labels) for labels in (short, long)]
        batch = collator(features)
        assert batch["labels"][0, :len(short)].tolist() == short
        assert (batch["labels"][0, len(short):] == -100).all()
        assert batch["labels"][1].tolist() == long
        checks["labels_and_padding"] = True
        checks["cpu_fp32"] = all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
        checks["only_lora_trainable"] = all(not p.requires_grad or "lora_" in n for n, p in model.named_parameters())
        checks["nonzero_finite_adapter_gradient"] = False

    class CancelCallback(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            if diagnostics:
                grads = [p.grad for n, p in model.named_parameters()
                         if "lora_" in n and p.grad is not None]
                assert grads and all(torch.isfinite(g).all() for g in grads)
                checks["nonzero_finite_adapter_gradient"] |= any(g.abs().sum().item() > 0 for g in grads)
            return control

        def on_step_begin(self, args, state, control, **kwargs):
            if cancelled():
                control.should_training_stop = True
            return control

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=collator,
        callbacks=[CancelCallback()],
    )
    result = trainer.train()
    import math

    if not math.isfinite(result.training_loss):
        raise RuntimeError("non-finite training loss")
    if cancelled():
        raise InterruptedError("training cancelled")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    import hashlib

    manifest = {
        "dataset_sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
        "base_model": MODEL_ID,
        "base_revision": MODEL_REVISION,
        "parameters": params,
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "training_loss": result.training_loss,
        "steps": int(result.global_step),
        "batch_size": 1,
        "precision": "fp32",
        "device": "cpu",
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "rss_start_bytes": rss_start,
        "rss_peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "smoke_quality_claim": False,
    }
    if diagnostics:
        checks["nonzero_lora_b"] = any(
            p.detach().abs().sum().item() > 0 for n, p in model.named_parameters() if "lora_B" in n
        )
        assert all(checks.values()), checks
        manifest["diagnostics"] = checks
        manifest["learning_rate"] = learning_rate
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
