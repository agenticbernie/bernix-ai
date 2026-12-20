"""Fast stdlib-only tests: no torch, transformers, model downloads or server."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from bernix.argument_recipe import (
    LABELS, MODEL_ID, MODEL_REVISION, RECIPE, compare, load_dataset, score, token_report,
)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ("train.jsonl", "test.jsonl", "metadata.json", "frozen.json"):
            shutil.copyfile(RECIPE / name, self.root / name)

    def rows(self, split="train"):
        return [json.loads(line) for line in (self.root / f"{split}.jsonl").read_text().splitlines()]

    def write_rows(self, rows, split="train"):
        (self.root / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )

    def metadata(self):
        return json.loads((self.root / "metadata.json").read_text())

    def write_metadata(self, items):
        (self.root / "metadata.json").write_text(json.dumps(items))

    def test_frozen_balanced_corpus(self):
        rows, metadata, _ = load_dataset(self.root)
        self.assertEqual({k: len(v) for k, v in rows.items()}, {"train": 120, "test": 30})
        self.assertEqual(len(metadata), 150)
        self.assertEqual(len({m["group_id"] for m in metadata}), 25)
        self.assertEqual(len({m["pair_id"] for m in metadata}), 75)
        self.assertEqual(len({r["input"] for rs in rows.values() for r in rs}), 150)

    def test_schema_rejects_metadata_in_training_rows(self):
        rows = self.rows()
        rows[0]["group_id"] = "hidden"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "input/output"):
            load_dataset(self.root)

    def test_labels_not_multiple_choice(self):
        rows = self.rows()
        rows[0]["output"] = "A"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "unknown label"):
            load_dataset(self.root)

    def test_nonstring_and_blank_values(self):
        for value in (None, 2, " "):
            with self.subTest(value=value):
                rows = self.rows()
                rows[0]["input"] = value
                self.write_rows(rows)
                with self.assertRaisesRegex(ValueError, "nonempty strings"):
                    load_dataset(self.root)

    def test_wrong_count_and_balance(self):
        rows = self.rows()
        self.write_rows(rows[:-1])
        with self.assertRaisesRegex(ValueError, "balanced"):
            load_dataset(self.root)
        rows[0]["output"] = "HOP_LE"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "balanced"):
            load_dataset(self.root)

    def test_normalized_duplicates_within_split(self):
        rows = self.rows()
        rows[1]["input"] = "  " + rows[0]["input"].upper().replace(" ", "  ")
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "duplicate input"):
            load_dataset(self.root)

    def test_duplicate_across_splits(self):
        rows = self.rows("test")
        rows[0]["input"] = self.rows()[0]["input"]
        self.write_rows(rows, "test")
        with self.assertRaisesRegex(ValueError, "duplicate input"):
            load_dataset(self.root)

    def test_group_leakage(self):
        metadata = self.metadata()
        metadata[-1]["group_id"] = metadata[0]["group_id"]
        self.write_metadata(metadata)
        with self.assertRaisesRegex(ValueError, "group leakage"):
            load_dataset(self.root)

    def test_pair_cannot_span_groups(self):
        metadata = self.metadata()
        metadata[0]["group_id"] = "other-scenario"
        self.write_metadata(metadata)
        with self.assertRaisesRegex(ValueError, "contrast pair"):
            load_dataset(self.root)

    def test_pair_requires_two_different_labels(self):
        metadata = self.metadata()
        metadata[0]["pair_id"] = "orphan"
        self.write_metadata(metadata)
        with self.assertRaisesRegex(ValueError, "contrast pair"):
            load_dataset(self.root)

    def test_metadata_coverage_unique_and_typed(self):
        original = self.metadata()
        for bad in (original[:-1], original + [original[0]],
                    [{**original[0], "row": True}] + original[1:]):
            with self.subTest(bad=bad[0]):
                self.write_metadata(bad)
                with self.assertRaises(ValueError):
                    load_dataset(self.root)

    def test_frozen_hashes_reject_nonduplicate_edits(self):
        rows = self.rows()
        rows[0]["input"] += " Changed."
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "frozen dataset hashes"):
            load_dataset(self.root)

    def test_cli_without_ml_imports(self):
        # The default validation command must also work with ML imports blocked.
        code = '''
import sys
class NoML:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'peft', 'datasets'}:
            raise RuntimeError('ML import forbidden: ' + fullname)
sys.meta_path.insert(0, NoML())
from bernix.argument_recipe import main
sys.argv = ['argument_recipe', 'validate']
main()
'''
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["counts"]["test"]["HOP_LE"], 5)


class CompareGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.adapter = self.root / "adapter"
        self.adapter.mkdir()
        _, _, hashes = load_dataset(RECIPE)
        self.manifest = {
            "base_model": MODEL_ID, "base_revision": MODEL_REVISION,
            "dataset_sha256": hashes["train.jsonl"],
        }

    def write_adapter(self, manifest=None, targets=None):
        (self.adapter / "manifest.json").write_text(json.dumps(
            self.manifest if manifest is None else manifest
        ))
        (self.adapter / "adapter_config.json").write_text(json.dumps({
            "target_modules": ["q", "v"] if targets is None else targets
        }))

    def test_rejects_old_adapter_wrong_dataset_base_or_revision(self):
        for field in self.manifest:
            with self.subTest(field=field):
                self.write_adapter({**self.manifest, field: "wrong"})
                with self.assertRaisesRegex(ValueError, "frozen train set and pinned base"):
                    compare(RECIPE, self.adapter, self.root / "comparison")
                self.assertFalse((self.root / "comparison").exists())

    def test_rejects_non_qv_before_loading_model(self):
        self.write_adapter(targets=["k", "v"])
        with self.assertRaisesRegex(ValueError, "q/v LoRA"):
            compare(RECIPE, self.adapter, self.root / "comparison")

    def test_output_directory_is_never_overwritten(self):
        self.write_adapter()
        output = self.root / "comparison"
        output.mkdir()
        marker = output / "metrics.json"
        marker.write_text("keep existing results")
        with self.assertRaises(FileExistsError):
            compare(RECIPE, self.adapter, output)
        self.assertEqual(marker.read_text(), "keep existing results")


class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        datasets, cls.metadata, _ = load_dataset(RECIPE)
        cls.rows = datasets["test"]
        cls.gold = [r["output"] for r in cls.rows]

    def test_perfect_including_pairs(self):
        result = score(self.rows, self.gold, self.metadata)
        self.assertEqual(result["correct"], 30)
        self.assertEqual(result["macro_f1"], 1)
        self.assertEqual(result["pairs_both_correct"], 15)
        self.assertEqual(result["hop_le_as_fallacy"], 0)

    def test_invalid_outputs_wrong_not_discarded(self):
        result = score(self.rows, ["A"] * 30, self.metadata)
        self.assertEqual(result["invalid_outputs"], 30)
        self.assertEqual(result["total"], 30)
        self.assertEqual(result["macro_f1"], 0)
        self.assertEqual(result["pairs_both_correct"], 0)
        self.assertEqual(result["hop_le_wrong_total"], 5)
        self.assertEqual(result["hop_le_as_fallacy"], 0)

    def test_no_extraction_case_folding_or_whitespace_normalization(self):
        predictions = self.gold.copy()
        predictions[0] = "KHAI_QUAT_VOI because ..."
        predictions[1] = "hop_le"
        predictions[2] = " PHU_DINH_TIEN_DE "
        result = score(self.rows, predictions, self.metadata)
        self.assertEqual(result["invalid_outputs"], 3)
        self.assertEqual(result["correct"], 27)
        self.assertEqual(result["pairs_both_correct"], 13)

    def test_macro_f1_uses_all_six_labels_and_invalid_fn(self):
        predictions = ["HOP_LE"] * 30
        predictions[1] = "not a label"  # one of five valid examples
        result = score(self.rows, predictions, self.metadata)
        self.assertAlmostEqual(result["macro_f1"], (8 / (8 + 25 + 1)) / 6)
        self.assertEqual(result["per_label"]["HOP_LE"], {"tp": 4, "fp": 25, "fn": 1, "f1": 8 / 34})

    def test_valid_false_accusation_vs_insufficient_vs_invalid(self):
        predictions = self.gold.copy()
        valid_indexes = [i for i, label in enumerate(self.gold) if label == "HOP_LE"]
        for i, prediction in zip(valid_indexes, [LABELS[0], LABELS[1], "CHUA_DU_DU_KIEN", "?", "HOP_LE"]):
            predictions[i] = prediction
        result = score(self.rows, predictions, self.metadata)
        self.assertEqual(result["hop_le_as_fallacy"], 2)
        self.assertEqual(result["hop_le_as_insufficient"], 1)
        self.assertEqual(result["hop_le_wrong_total"], 4)
        self.assertEqual(result["pairs_both_correct"], 11)

    def test_rejects_prediction_length_type_and_incomplete_pairs(self):
        for predictions in (self.gold[:-1], [None] * 30):
            with self.assertRaises(ValueError):
                score(self.rows, predictions, self.metadata)
        with self.assertRaisesRegex(ValueError, "pair metadata"):
            score(self.rows, self.gold, self.metadata[:-1])


class TokenTests(unittest.TestCase):
    class Tokenizer:
        unk_token_id = 0

        def __call__(self, text=None, text_target=None, truncation=None):
            assert truncation is False
            return {"input_ids": [1] * int(text if text is not None else text_target)}

    def test_128_boundary_no_truncation(self):
        result = token_report({"train": [{"input": "128", "output": "16"}]}, self.Tokenizer())
        self.assertEqual(result["train"]["max_input_tokens"], 128)
        self.assertEqual(result["train"]["truncated_examples"], 0)

    def test_input_and_target_overflow_rejected(self):
        for row in ({"input": "129", "output": "5"}, {"input": "5", "output": "129"}):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "refusing truncation"):
                token_report({"test": [row]}, self.Tokenizer())

    def test_unknown_tokens_reported_not_hidden(self):
        class UnknownTokenizer(self.Tokenizer):
            def __call__(self, *args, **kwargs):
                result = super().__call__(*args, **kwargs)
                result["input_ids"][0] = 0
                return result
        result = token_report({"test": [{"input": "3", "output": "1"}]}, UnknownTokenizer())
        self.assertEqual(result["test"]["inputs_with_unknown_tokens"], 1)
        self.assertEqual(result["test"]["input_unknown_token_count"], 1)
        self.assertEqual(result["test"]["output_unknown_token_count"], 1)


if __name__ == "__main__":
    unittest.main()
