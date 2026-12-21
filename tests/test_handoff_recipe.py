"""Model-free handoff data, rubric and experiment guards."""
import inspect
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from bernix.handoff_recipe import RECIPE, aggregate, compare, grade, load_dataset, rescore, select
from bernix.trainer import train


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "data"
        shutil.copytree(RECIPE, self.root)

    def mutate(self, name, fn):
        path = self.root / name
        data = json.loads(path.read_text())
        fn(data)
        path.write_text(json.dumps(data))

    def test_frozen_data_and_all_targets(self):
        data, meta, frozen = load_dataset(self.root)
        self.assertEqual({s: len(r) for s, r in data.items()}, {"train": 160, "dev": 40, "test": 40})
        self.assertEqual(frozen["seed"], 42)
        for m in meta:
            self.assertTrue(grade(data[m["split"]][m["row"]]["output"], m["expected"])["all_three"])

    def test_duplicate_input(self):
        path = self.root / "train.jsonl"
        rows = path.read_text().splitlines()
        rows[1] = rows[0]
        path.write_text("\n".join(rows) + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate input"):
            load_dataset(self.root)

    def test_group_and_family_leakage(self):
        for field in ("group_id", "template_family"):
            with self.subTest(field=field):
                shutil.copyfile(RECIPE / "metadata.json", self.root / "metadata.json")
                self.mutate("metadata.json", lambda m: m[-1].update({field: m[0][field]}))
                with self.assertRaisesRegex(ValueError, "leakage"):
                    load_dataset(self.root)

    def test_missing_and_duplicate_metadata(self):
        for change in (lambda m: m.pop(), lambda m: m.append(m[0])):
            shutil.copyfile(RECIPE / "metadata.json", self.root / "metadata.json")
            self.mutate("metadata.json", change)
            with self.assertRaises(ValueError):
                load_dataset(self.root)

    def test_modified_prompt_rejected(self):
        path = self.root / "train.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        rows[0]["input"] += " Changed."
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "frozen"):
            load_dataset(self.root)

    def test_wrong_gold_rejected(self):
        self.mutate("metadata.json", lambda m: m[0]["expected"].update(owner="Nobody"))
        with self.assertRaisesRegex(ValueError, "target"):
            load_dataset(self.root)

    def test_rubric_fields_and_uncertainty(self):
        expected = dict(owner="Alex", action="send the brief", deadline="Friday")
        correct = grade("Alex will send the brief by Friday.", expected)
        self.assertTrue(correct["all_three"])
        for text, field in (("Sam will send the brief by Friday.", "owner"),
                            ("Alex will delete the brief by Friday.", "action"),
                            ("Alex will send the brief by Monday.", "deadline")):
            result = grade(text, expected)
            self.assertFalse(result[field])
            self.assertFalse(result["all_three"])
        unknown = grade("The brief should arrive soon.", expected)
        self.assertTrue(unknown["uncertain"])
        self.assertTrue(unknown["deadline_unknown"])
        self.assertEqual(aggregate([correct, unknown])["total"], 2)

    def test_no_deadline_not_invented(self):
        expected = dict(owner="Alex", action="send the brief", deadline=None)
        self.assertTrue(grade("Alex will send the brief; no deadline specified.", expected)["all_three"])
        self.assertTrue(grade("Alex will send the brief by Friday.", expected)["invented_deadline"])
        self.assertFalse(grade("Alex will send the brief by Friday.", expected)["deadline"])
        self.assertTrue(grade("Alex will not send the brief; no deadline specified.", expected)["owner"])
        self.assertFalse(grade("Alex will not send the brief; no deadline specified.", expected)["action"])

    def test_absent_deadline_is_not_a_hallucinated_date(self):
        expected = dict(owner="Alex", action="send the brief", deadline=None)
        for absence in ("no deadline specified", "no scheduled deadline specified", "no due date set", "deadline not agreed"):
            result = grade(f"Alex will send the brief by {absence}.", expected)
            self.assertFalse(result["invented_deadline"])
            self.assertFalse(result["all_three"])
            self.assertFalse(result["deadline_unknown"])
        self.assertTrue(grade("Alex will send the brief by approval.", expected)["deadline_unknown"])
        self.assertTrue(grade("Alex will send the brief by next week.", expected)["invented_deadline"])
        self.assertTrue(grade("Alex will send the brief by 17:00.", expected)["invented_deadline"])

    def test_rescore_preserves_original_and_canonical_scores(self):
        from bernix.argument_recipe import sha256
        data, meta, frozen = load_dataset(self.root)
        original = Path(self.temp.name) / "original"
        original.mkdir()
        records = []
        for item in (m for m in meta if m["split"] == "test"):
            row = data["test"][item["row"]]
            records.append(row | item | dict(base_prediction=row["output"], adapter_prediction=row["output"]))
        predictions = original / "predictions.jsonl"
        predictions.write_text("".join(json.dumps(r) + "\n" for r in records))
        (original / "metrics.json").write_text(json.dumps(dict(split="test", frozen=frozen)))
        before = sha256(predictions)
        corrected = Path(self.temp.name) / "corrected"
        result = rescore(self.root, original, corrected)
        self.assertEqual(result["base"]["all_three"], 40)
        self.assertEqual(result["adapter"]["all_three"], 40)
        self.assertEqual(sha256(predictions), before)
        self.assertEqual(result["original_predictions_sha256"], before)
        with self.assertRaises(FileExistsError):
            rescore(self.root, original, corrected)
        records.pop()
        predictions.write_text("".join(json.dumps(r) + "\n" for r in records))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            rescore(self.root, original, Path(self.temp.name) / "bad")

    def test_mcp_defaults_unchanged(self):
        params = inspect.signature(train).parameters
        self.assertEqual(params["max_steps"].default, 5)
        self.assertEqual(params["learning_rate"].default, 5e-5)
        self.assertFalse(params["diagnostics"].default)

    def adapter(self):
        _, _, frozen = load_dataset(self.root)
        adapter = Path(self.temp.name) / "adapter"
        adapter.mkdir()
        from bernix.config import MODEL_ID, MODEL_REVISION
        (adapter / "manifest.json").write_text(json.dumps(dict(base_model=MODEL_ID,
            base_revision=MODEL_REVISION, dataset_sha256=frozen["sha256"]["train.jsonl"])))
        (adapter / "adapter_config.json").write_text(json.dumps(dict(target_modules=["q", "v"], r=8)))
        return adapter

    def test_test_requires_selection_before_model_import(self):
        with self.assertRaisesRegex(ValueError, "selection"):
            compare(self.root, self.adapter(), Path(self.temp.name) / "result", "test")

    def test_selected_hash_and_test_reuse_guard(self):
        from bernix.argument_recipe import sha256
        adapter = self.adapter()
        weights = adapter / "adapter_model.safetensors"
        weights.write_bytes(b"unit-test-placeholder-not-model-weights")
        _, _, frozen = load_dataset(self.root)
        selection = Path(self.temp.name) / "selection.json"
        selection.write_text(json.dumps(dict(adapter_sha256="wrong", frozen=frozen)))
        with self.assertRaisesRegex(ValueError, "selection does not match"):
            compare(self.root, adapter, Path(self.temp.name) / "result", "test", selection)
        self.assertFalse((selection.parent / "test-opened.json").exists())
        selection.write_text(json.dumps(dict(adapter_sha256=sha256(weights), frozen=frozen)))
        marker = selection.parent / "test-opened.json"
        marker.write_text("already opened")
        with self.assertRaises(FileExistsError):
            compare(self.root, adapter, Path(self.temp.name) / "result", "test", selection)
        self.assertEqual(marker.read_text(), "already opened")

    def test_existing_output_preserved(self):
        adapter = self.adapter()
        out = Path(self.temp.name) / "result"
        out.mkdir()
        with self.assertRaises(FileExistsError):
            compare(self.root, adapter, out)

    def test_wrong_base_rejected(self):
        adapter = self.adapter()
        path = adapter / "manifest.json"
        m = json.loads(path.read_text())
        m["base_revision"] = "wrong"
        path.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, "pinned"):
            compare(self.root, adapter, Path(self.temp.name) / "result")

    def test_selection_protocol_and_no_overwrite(self):
        _, _, frozen = load_dataset(self.root)
        directories = []
        for i, lr in enumerate((5e-5, 5e-4)):
            path = Path(self.temp.name) / f"comparison-{i}"
            path.mkdir()
            metrics = dict(split="dev", frozen=frozen, adapter_sha256=f"hash-{i}",
                           training_manifest=dict(steps=300, learning_rate=lr),
                           base=dict(all_three=0),
                           adapter=dict(all_three=i, invented_deadline=0, uncertain=0))
            (path / "metrics.json").write_text(json.dumps(metrics))
            directories.append(path)
        selected = Path(self.temp.name) / "selection.json"
        self.assertEqual(select(self.root, directories, selected)["adapter_sha256"], "hash-1")
        with self.assertRaises(FileExistsError):
            select(self.root, directories, selected)
        first = json.loads((directories[0] / "metrics.json").read_text())
        first["adapter"]["all_three"] = 2
        (directories[0] / "metrics.json").write_text(json.dumps(first))
        with self.assertRaisesRegex(ValueError, "no initial dev improvement"):
            select(self.root, directories, Path(self.temp.name) / "other.json")

    def test_selection_rejects_test_metrics(self):
        _, _, frozen = load_dataset(self.root)
        out = Path(self.temp.name) / "dev"
        out.mkdir()
        (out / "metrics.json").write_text(json.dumps(dict(split="test", frozen=frozen)))
        with self.assertRaisesRegex(ValueError, "dev"):
            select(self.root, [out], Path(self.temp.name) / "selection.json")


if __name__ == "__main__":
    unittest.main()
