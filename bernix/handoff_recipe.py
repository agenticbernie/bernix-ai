"""Offline synthetic handoff experiment; no MCP defaults or tools are changed."""
import argparse
import importlib.metadata
import json
import re
from pathlib import Path

from .argument_recipe import (GENERATION, get_tokenizer, load_json, normalized,
                              offline, save_json, sha256, token_report)
from .config import MODEL_ID, MODEL_REVISION

RECIPE = Path(__file__).resolve().parents[1] / "recipes" / "handoff"


def load_dataset(root=RECIPE):
    root = Path(root)
    datasets, seen, hashes = {}, set(), {}
    for split, count in (("train", 160), ("dev", 40), ("test", 40)):
        path = root / f"{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != count:
            raise ValueError("unexpected split count")
        for row in rows:
            if set(row) != {"input", "output"} or any(not isinstance(v, str) or not v.strip() for v in row.values()):
                raise ValueError("expected nonempty input/output strings")
            key = normalized(row["input"])
            if key in seen:
                raise ValueError("duplicate input")
            seen.add(key)
        datasets[split] = rows
        hashes[path.name] = sha256(path)
    metadata = load_json(root / "metadata.json")
    positions, ids, groups, families = set(), set(), {}, {}
    for item in metadata:
        split, index = item["split"], item["row"]
        if split not in datasets or type(index) is not int or not 0 <= index < len(datasets[split]):
            raise ValueError("invalid metadata position")
        if (split, index) in positions or item["id"] in ids:
            raise ValueError("duplicate metadata")
        positions.add((split, index))
        ids.add(item["id"])
        for mapping, key in ((groups, "group_id"), (families, "template_family")):
            if mapping.setdefault(item[key], split) != split:
                raise ValueError("group/template leakage")
        expected = item["expected"]
        if set(expected) != {"owner", "action", "deadline"} or any(
            not isinstance(expected[k], str) or not expected[k] for k in ("owner", "action")
        ) or (expected["deadline"] is not None and not isinstance(expected["deadline"], str)):
            raise ValueError("invalid expected fields")
        if not grade(datasets[split][index]["output"], expected)["all_three"]:
            raise ValueError("target does not match expected fields")
    if len(positions) != 240:
        raise ValueError("incomplete metadata")
    hashes["metadata.json"] = sha256(root / "metadata.json")
    frozen = load_json(root / "frozen.json")
    if frozen["sha256"] != hashes or frozen["seed"] != 42:
        raise ValueError("frozen hashes or seed mismatch")
    return datasets, metadata, frozen


def grade(prediction, expected):
    """Conservative grammar rubric, not a general semantic evaluator.

    Unknown forms are retained as uncertain/incorrect, never silently discarded.
    """
    if not isinstance(prediction, str):
        raise ValueError("prediction must be a string")
    match = re.fullmatch(r"([A-Za-z]+) will (.+?)(?: by ([^.;]+)|; no deadline specified)\.", prediction.strip())
    if not match:
        return dict(owner=False, action=False, deadline=False, all_three=False,
                    uncertain=True, invented_deadline=False, deadline_unknown=True)
    owner, action, deadline = match.groups()
    # A malformed "by no deadline specified" is not an invented date.
    absent = deadline is not None and re.fullmatch(
        r"(?:no (?:scheduled )?(?:deadline|due date)(?: (?:has been |is )?(?:specified|set|agreed))?"
        r"|(?:deadline|due date) (?:is )?(?:not (?:specified|set|agreed)|unset))",
        normalized(deadline),
    ) is not None
    temporal = deadline is not None and re.search(
        r"\d|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
        r"january|february|march|april|may|june|july|august|september|october|november|december|"
        r"today|tomorrow|tonight|yesterday|week|month|year|day|hour|minute|noon|midnight)\b",
        deadline, re.IGNORECASE,
    ) is not None
    unknown_deadline = deadline is not None and not absent and not temporal
    checks = {"owner": normalized(owner) == normalized(expected["owner"]),
              "action": normalized(action) == normalized(expected["action"]),
              "deadline": deadline == expected["deadline"]}
    return {**checks, "all_three": all(checks.values()), "uncertain": unknown_deadline,
            "invented_deadline": expected["deadline"] is None and temporal and not absent,
            "deadline_unknown": unknown_deadline}


def aggregate(grades):
    keys = ("owner", "action", "deadline", "all_three", "uncertain", "invented_deadline", "deadline_unknown")
    return {"total": len(grades), **{k: sum(g[k] for g in grades) for k in keys}}


def validate(root, tokenizer=False):
    datasets, _, frozen = load_dataset(root)
    result = {"counts": {s: len(r) for s, r in datasets.items()}, "frozen": frozen,
              "source_sha256": {"handoff_recipe.py": sha256(__file__),
                                "trainer.py": sha256(Path(__file__).with_name("trainer.py"))}}
    if tokenizer:
        offline()
        result["tokens"] = token_report(datasets, get_tokenizer())
    return result


def train_local(root, output, steps=300, learning_rate=5e-5):
    offline()
    if not 1 <= steps <= 1000 or learning_rate not in (5e-5, 5e-4):
        raise ValueError("only 1..1000 steps and preregistered learning rates allowed")
    validation = validate(root, True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "validation-before-training.json", validation)
    from .trainer import train
    manifest = train(str(Path(root) / "train.jsonl"), str(output / "adapter"), steps,
                     learning_rate=learning_rate, diagnostics=True)
    if validate(root)["frozen"] != validation["frozen"]:
        raise ValueError("dataset changed during training")
    return manifest


def check_adapter(root, adapter):
    datasets, metadata, frozen = load_dataset(root)
    manifest = load_json(adapter / "manifest.json")
    if (manifest["base_model"] != MODEL_ID or manifest["base_revision"] != MODEL_REVISION
            or manifest["dataset_sha256"] != frozen["sha256"]["train.jsonl"]):
        raise ValueError("adapter must match pinned base and frozen train data")
    config = load_json(adapter / "adapter_config.json")
    if set(config["target_modules"]) != {"q", "v"} or config["r"] != 8:
        raise ValueError("expected q/v r=8")
    return datasets, metadata, frozen, manifest


def compare(root, adapter, output, split="dev", selection=None):
    offline()
    adapter, output = Path(adapter), Path(output)
    datasets, metadata, frozen, manifest = check_adapter(root, adapter)
    if split not in ("dev", "test", "smoke"):
        raise ValueError("invalid comparison split")
    if output.exists():
        raise FileExistsError(output)
    if split == "test":
        if selection is None:
            raise ValueError("test requires a frozen dev selection")
        selected = load_json(selection)
        if (selected["adapter_sha256"] != sha256(adapter / "adapter_model.safetensors")
                or selected["frozen"] != frozen):
            raise ValueError("selection does not match adapter/data")
        # A run-local exclusive marker prevents accidentally reusing test for tuning.
        with (Path(selection).parent / "test-opened.json").open("x") as f:
            json.dump({"selection": sha256(selection), "output": str(output)}, f)
    output.mkdir(parents=True, exist_ok=False)
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForSeq2SeqLM, GenerationConfig
    torch.set_num_threads(1)
    tokenizer = get_tokenizer()
    tokens = token_report(datasets, tokenizer)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                                local_files_only=True).cpu().float().eval()
    decoding = GenerationConfig(**GENERATION, decoder_start_token_id=model.config.decoder_start_token_id,
                                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    data_split = "train" if split == "smoke" else split
    rows = datasets[data_split][:2] if split == "smoke" else datasets[data_split]
    meta = sorted((m for m in metadata if m["split"] == data_split), key=lambda m: m["row"])[:len(rows)]
    encoded = [tokenizer(r["input"], return_tensors="pt", truncation=False) for r in rows]

    def predict(current):
        with torch.inference_mode():
            return [tokenizer.decode(current.generate(**x, generation_config=decoding)[0],
                                     skip_special_tokens=True) for x in encoded]

    base = predict(model)
    adapted = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
    saved = load_file(str(adapter / "adapter_model.safetensors"))
    loaded = get_peft_model_state_dict(adapted)
    reload_exact = saved.keys() == loaded.keys() and all(torch.equal(v, loaded[k].cpu()) for k, v in saved.items())
    if not reload_exact or not any(v.abs().sum() > 0 for k, v in saved.items() if "lora_B" in k):
        raise RuntimeError("adapter reload/updated weight check failed")
    tuned = predict(adapted)
    records = [{**m, **r, "base_prediction": b, "adapter_prediction": a,
                "base_grade": grade(b, m["expected"]), "adapter_grade": grade(a, m["expected"])}
               for r, m, b, a in zip(rows, meta, base, tuned)]
    (output / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    result = {"split": split, "frozen": frozen, "training_manifest": manifest,
              "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
              "generation": decoding.to_dict(), "tokens": tokens, "reload_exact": reload_exact,
              "versions": {name: importlib.metadata.version(name) for name in
                           ("torch", "transformers", "peft", "datasets", "tokenizers")},
              "base": aggregate([r["base_grade"] for r in records]),
              "adapter": aggregate([r["adapter_grade"] for r in records]),
              "changed_predictions": sum(a != b for a, b in zip(base, tuned))}
    save_json(output / "metrics.json", result)
    return result


def select(root, comparisons, output):
    _, _, frozen = load_dataset(root)
    metrics = [load_json(Path(p) / "metrics.json") for p in comparisons]
    if not 1 <= len(metrics) <= 2 or any(m["split"] != "dev" or m["frozen"] != frozen for m in metrics):
        raise ValueError("selection requires one or two matching dev comparisons")
    if metrics[0]["training_manifest"].get("learning_rate") != 5e-5 or any(
        m["training_manifest"]["steps"] != 300 for m in metrics
    ) or (len(metrics) == 2 and metrics[1]["training_manifest"].get("learning_rate") != 5e-4):
        raise ValueError("selection must follow the preregistered 300-step learning-rate protocol")
    if len(metrics) == 2 and metrics[0]["adapter"]["all_three"] > metrics[0]["base"]["all_three"]:
        raise ValueError("alternative only permitted after no initial dev improvement")
    best = max(metrics, key=lambda m: (m["adapter"]["all_three"], -m["adapter"]["invented_deadline"],
                                      -m["adapter"]["uncertain"]))
    result = {"adapter_sha256": best["adapter_sha256"], "frozen": frozen,
              "dev_scores": [{k: m[k] for k in ("adapter_sha256", "base", "adapter")} for m in metrics]}
    with Path(output).open("x") as f:
        json.dump(result, f, indent=2)
    return result


def rescore(root, comparison, output):
    """Audit a scoring bug fix without model calls or overwriting original evidence."""
    datasets, metadata, frozen = load_dataset(root)
    comparison, output = Path(comparison), Path(output)
    original = load_json(comparison / "metrics.json")
    split = original["split"]
    if split not in ("dev", "test") or original["frozen"] != frozen:
        raise ValueError("rescore requires matching frozen dev/test evidence")
    records = [json.loads(line) for line in (comparison / "predictions.jsonl").read_text().splitlines()]
    meta = sorted((m for m in metadata if m["split"] == split), key=lambda m: m["row"])
    if len(records) != len(meta):
        raise ValueError("incomplete original predictions")
    for record, row, item in zip(records, datasets[split], meta):
        if any(record.get(k) != v for k, v in (row | item).items()):
            raise ValueError("original predictions do not match locked examples")
        for variant in ("base", "adapter"):
            record[variant + "_grade"] = grade(record[variant + "_prediction"], item["expected"])
    result = {**original,
              "scoring_correction": "Post-test implementation bug fix: an explicit absence of a deadline is not an invented date. Canonical correctness is unchanged; no regeneration or reselection.",
              "original_metrics_sha256": sha256(comparison / "metrics.json"),
              "original_predictions_sha256": sha256(comparison / "predictions.jsonl"),
              "scorer_sha256": sha256(__file__),
              "base": aggregate([r["base_grade"] for r in records]),
              "adapter": aggregate([r["adapter_grade"] for r in records])}
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "metrics.json", result)
    (output / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=RECIPE)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("validate")
    p.add_argument("--tokenizer", action="store_true")
    p = commands.add_parser("train")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p = commands.add_parser("compare")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=("smoke", "dev", "test"), default="dev")
    p.add_argument("--selection", type=Path)
    p = commands.add_parser("select")
    p.add_argument("--comparisons", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("rescore", help="audit existing predictions without rerunning inference")
    p.add_argument("--comparison", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "rescore":
        result = rescore(args.dataset, args.comparison, args.output)
    elif args.command == "validate":
        result = validate(args.dataset, args.tokenizer)
    elif args.command == "train":
        result = train_local(args.dataset, args.output, args.steps, args.learning_rate)
    elif args.command == "select":
        result = select(args.dataset, args.comparisons, args.output)
    else:
        result = compare(args.dataset, args.adapter, args.output, args.split, args.selection)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
