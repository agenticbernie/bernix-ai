"""Offline Vietnamese argument recipe. The generic MCP/trainer remain unchanged.

python -m bernix.argument_recipe {validate,train,compare} --help
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import unicodedata

from .config import MODEL_ID, MODEL_REVISION

LABELS = (
    "KHAI_QUAT_VOI",
    "PHU_DINH_TIEN_DE",
    "LAP_LUAN_VONG_TRON",
    "VIEN_DAN_SAI_THAM_QUYEN",
    "HOP_LE",
    "CHUA_DU_DU_KIEN",
)
FALLACIES = frozenset(LABELS[:4])
RECIPE = Path(__file__).resolve().parents[1] / "recipes" / "vi_argument"
PINNED_REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
GENERATION = {"max_new_tokens": 64, "do_sample": False, "num_beams": 1}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def load_dataset(root):
    """Strict recipe validation, independent of ML packages and network access."""
    root = Path(root)
    datasets, seen, hashes = {}, set(), {}
    for split, count in (("train", 120), ("test", 30)):
        path = root / f"{split}.jsonl"
        rows = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {"input", "output"}:
                raise ValueError(f"{split}:{number}: expected only input/output")
            if any(not isinstance(v, str) or not v.strip() for v in row.values()):
                raise ValueError(f"{split}:{number}: expected nonempty strings")
            if row["output"] not in LABELS:
                raise ValueError(f"{split}:{number}: unknown label")
            key = normalized(row["input"])
            if key in seen:
                raise ValueError(f"{split}:{number}: duplicate input")
            seen.add(key)
            rows.append(row)
        if len(rows) != count or Counter(r["output"] for r in rows) != Counter(
            {label: count // 6 for label in LABELS}
        ):
            raise ValueError(f"{split}: expected {count} balanced examples")
        datasets[split] = rows
        hashes[path.name] = sha256(path)

    metadata = load_json(root / "metadata.json")
    if not isinstance(metadata, list):
        raise ValueError("metadata must be a list")
    positions, ids, groups, pairs = set(), set(), defaultdict(set), defaultdict(list)
    for item in metadata:
        if not isinstance(item, dict) or set(item) != {
            "id", "split", "row", "group_id", "pair_id"
        }:
            raise ValueError("invalid metadata schema")
        if any(not isinstance(item[k], str) or not item[k].strip()
               for k in ("id", "split", "group_id", "pair_id")):
            raise ValueError("metadata IDs must be nonempty strings")
        split, index = item["split"], item["row"]
        if split not in datasets or type(index) is not int or not 0 <= index < len(datasets[split]):
            raise ValueError("invalid metadata position")
        position = (split, index)
        if position in positions or item["id"] in ids:
            raise ValueError("duplicate metadata position or ID")
        positions.add(position)
        ids.add(item["id"])
        groups[item["group_id"]].add(split)
        pairs[item["pair_id"]].append(item)
    if len(positions) != 150:
        raise ValueError("metadata must cover every example exactly once")
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("group leakage across train/test")
    for pair in pairs.values():
        if (len(pair) != 2 or len({p["group_id"] for p in pair}) != 1
                or len({p["split"] for p in pair}) != 1
                or len({datasets[p["split"]][p["row"]]["output"] for p in pair}) != 2):
            raise ValueError("each contrast pair must have two different labels in one group/split")
    hashes["metadata.json"] = sha256(root / "metadata.json")
    frozen = load_json(root / "frozen.json")
    if frozen != {"schema_version": 1, "sha256": hashes}:
        raise ValueError("frozen dataset hashes do not match; do not tune against test")
    return datasets, metadata, hashes


def token_report(datasets, tokenizer):
    report = {}
    for split, rows in datasets.items():
        inputs = [tokenizer(r["input"], truncation=False)["input_ids"] for r in rows]
        outputs = [tokenizer(text_target=r["output"], truncation=False)["input_ids"] for r in rows]
        if any(len(ids) > 128 for ids in inputs + outputs):
            raise ValueError(f"{split}: input or target exceeds 128 tokens; refusing truncation")
        # T5's vocabulary is not fully Vietnamese: expose loss, not just length.
        report[split] = {
            "examples": len(rows),
            "max_input_tokens": max(map(len, inputs)),
            "max_output_tokens": max(map(len, outputs)),
            "inputs_with_unknown_tokens": sum(tokenizer.unk_token_id in x for x in inputs),
            "input_unknown_token_count": sum(x.count(tokenizer.unk_token_id) for x in inputs),
            "output_unknown_token_count": sum(x.count(tokenizer.unk_token_id) for x in outputs),
            "truncated_examples": 0,
        }
    return report


def score(rows, predictions, metadata):
    if len(rows) != len(predictions):
        raise ValueError("prediction count mismatch")
    if any(not isinstance(p, str) for p in predictions):
        raise ValueError("predictions must be strings")
    correct = [r["output"] == p for r, p in zip(rows, predictions)]
    per_label = {}
    for label in LABELS:
        tp = sum(r["output"] == label and p == label for r, p in zip(rows, predictions))
        fp = sum(r["output"] != label and p == label for r, p in zip(rows, predictions))
        fn = sum(r["output"] == label and p != label for r, p in zip(rows, predictions))
        per_label[label] = {"tp": tp, "fp": fp, "fn": fn,
                            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}
    pairs = defaultdict(list)
    for item in metadata:
        if item["split"] == "test":
            pairs[item["pair_id"]].append(item["row"])
    if sorted(i for indexes in pairs.values() for i in indexes) != list(range(len(rows))) or any(
        len(indexes) != 2 for indexes in pairs.values()
    ):
        raise ValueError("test pair metadata must cover all rows in pairs")
    valid_outputs = [p for r, p in zip(rows, predictions) if r["output"] == "HOP_LE"]
    return {
        "correct": sum(correct), "total": len(rows),
        "accuracy": sum(correct) / len(rows),
        "macro_f1": sum(m["f1"] for m in per_label.values()) / len(LABELS),
        "pairs_both_correct": sum(all(correct[i] for i in indexes) for indexes in pairs.values()),
        "pairs_total": len(pairs),
        "hop_le_total": len(valid_outputs),
        "hop_le_as_fallacy": sum(p in FALLACIES for p in valid_outputs),
        "hop_le_as_insufficient": valid_outputs.count("CHUA_DU_DU_KIEN"),
        "hop_le_wrong_total": sum(p != "HOP_LE" for p in valid_outputs),
        "invalid_outputs": sum(p not in LABELS for p in predictions),
        "per_label": per_label,
    }


def offline():
    # No download/upload or background telemetry, even on a cold cache.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true")
    if MODEL_REVISION != PINNED_REVISION:
        raise ValueError("recipe requires the existing pinned FLAN-T5-small revision")


def get_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True
    )


def validate(root, with_tokenizer=False):
    datasets, _, hashes = load_dataset(root)
    result = {"sha256": hashes, "counts": {
        split: dict(Counter(r["output"] for r in rows)) for split, rows in datasets.items()
    }}
    if with_tokenizer:
        offline()
        result["tokens"] = token_report(datasets, get_tokenizer())
    return result


def train_local(root, output, steps):
    offline()
    if not 1 <= steps <= 1000:
        raise ValueError("steps must be between 1 and 1000")
    # Lock/validate test before the first optimizer update; never pass it to trainer.
    validation = validate(root, with_tokenizer=True)
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "validation-before-training.json", validation)
    with (out / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, "-m", "bernix.worker", str(Path(root).resolve() / "train.jsonl"),
             str(out / "adapter"), str(steps)], stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    # Detect accidental concurrent edits as well.
    if validate(root, with_tokenizer=False)["sha256"] != validation["sha256"]:
        raise ValueError("dataset changed during training")
    return load_json(out / "adapter" / "manifest.json")


def compare(root, adapter, output):
    offline()
    datasets, metadata, hashes = load_dataset(root)
    adapter = Path(adapter)
    manifest = load_json(adapter / "manifest.json")
    if (manifest.get("base_model") != MODEL_ID or manifest.get("base_revision") != MODEL_REVISION
            or manifest.get("dataset_sha256") != hashes["train.jsonl"]):
        raise ValueError("adapter must use this frozen train set and pinned base")
    config = load_json(adapter / "adapter_config.json")
    if set(config.get("target_modules", [])) != {"q", "v"}:
        raise ValueError("expected q/v LoRA adapter")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, GenerationConfig, set_seed

    set_seed(42)
    torch.set_num_threads(1)
    tokenizer = get_tokenizer()  # one shared tokenizer, NOT an adapter-specific copy
    tokens = token_report(datasets, tokenizer)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True
    ).to("cpu").eval()
    decoding = GenerationConfig(
        **GENERATION, decoder_start_token_id=model.config.decoder_start_token_id,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    encoded = [tokenizer(row["input"], return_tensors="pt", truncation=False)
               for row in datasets["test"]]

    def predict(current):
        with torch.inference_mode():
            return [tokenizer.decode(current.generate(**x, generation_config=decoding)[0],
                                     skip_special_tokens=True) for x in encoded]

    base_outputs = predict(model)
    adapted = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
    adapter_outputs = predict(adapted)
    test_meta = sorted((m for m in metadata if m["split"] == "test"), key=lambda m: m["row"])
    predictions = []
    for row, item, base, tuned in zip(datasets["test"], test_meta, base_outputs, adapter_outputs):
        predictions.append({**item, **row, "base_prediction": base, "adapter_prediction": tuned,
                            "base_correct": base == row["output"],
                            "adapter_correct": tuned == row["output"]})
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    base_score = score(datasets["test"], base_outputs, metadata)
    adapter_score = score(datasets["test"], adapter_outputs, metadata)
    result = {
        "base_model": MODEL_ID, "base_revision": MODEL_REVISION,
        "dataset_sha256": hashes, "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
        "training_manifest": manifest, "generation": decoding.to_dict(),
        "input_max_length": 128, "truncation": False, "device": "cpu", "seed": 42,
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "transformers", "peft", "tokenizers", "datasets")},
        "tokens": tokens, "base": base_score, "adapter": adapter_score,
        "changed_predictions": sum(b != a for b, a in zip(base_outputs, adapter_outputs)),
        "adapter_only_correct": sum(p["adapter_correct"] and not p["base_correct"] for p in predictions),
        "base_only_correct": sum(p["base_correct"] and not p["adapter_correct"] for p in predictions),
        "interpretation": (
            "Higher accuracy and macro-F1 on this small synthetic test only; not a general quality claim."
            if adapter_score["correct"] > base_score["correct"] and adapter_score["macro_f1"] > base_score["macro_f1"]
            else "No evidence of improvement on both accuracy and macro-F1; stop, do not tune on test."
        ),
    }
    save_json(out / "metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=RECIPE)
    commands = parser.add_subparsers(dest="command", required=True)
    validator = commands.add_parser("validate", help="offline schema, balance, leakage and frozen hashes")
    validator.add_argument("--tokenizer", action="store_true", help="also require real cached tokenizer")
    trainer = commands.add_parser("train", help="offline batch-1 CPU q/v LoRA; fresh output directory")
    trainer.add_argument("--output", required=True, type=Path)
    trainer.add_argument("--steps", type=int, default=120)
    comparer = commands.add_parser("compare", help="same test, tokenizer and greedy decoding for both")
    comparer.add_argument("--adapter", required=True, type=Path)
    comparer.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "validate":
        result = validate(args.dataset, args.tokenizer)
    elif args.command == "train":
        result = train_local(args.dataset, args.output, args.steps)
    else:
        result = compare(args.dataset, args.adapter, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
