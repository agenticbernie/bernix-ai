#!/usr/bin/env python3
"""Generate and validate the frozen synthetic English handoff corpus (stdlib only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import unicodedata
from datetime import date, timedelta
from pathlib import Path
from typing import Any

SEED = 42
PROMPT = (
    "Write one handoff sentence stating the final owner, next action, and deadline. "
    "If no deadline is given, say no deadline specified.\nConversation:\n"
)
SPLITS = ("train", "dev", "test")
KINDS = ("plain", "reassigned", "deadline_changed", "no_deadline")
EXPECTED_ROWS = {"train": 160, "dev": 40, "test": 40}
EXPECTED_GROUPS = {"train": 80, "dev": 20, "test": 20}
MAX_INPUT_WORDS = 75

NAMES = (
    "Ava", "Ben", "Chloe", "Daniel", "Elena", "Finn", "Grace", "Hugo",
    "Imani", "Jack", "Kira", "Liam", "Maya", "Noah", "Olivia", "Pavel",
    "Quinn", "Rosa", "Sam", "Tessa", "Uma", "Victor", "Wren", "Xander",
    "Yara", "Zane", "Aiden", "Brooke", "Colin", "Dev", "Eli", "Farah",
    "Gabe", "Hana", "Isaac", "Jules", "Keiko", "Luca", "Nia", "Owen",
)

PROJECTS = (
    "mobile checkout", "partner portal", "customer onboarding", "billing refresh",
    "spring release", "help center", "account settings", "subscription renewal",
    "analytics dashboard", "team workspace", "shipping workflow", "trial signup",
    "returns process", "invoice reminders", "security review", "catalog update",
    "regional launch", "service migration", "vendor intake", "loyalty program",
    "device enrollment", "support handoff", "data export", "pricing change",
    "warehouse pilot", "employee directory", "status page", "reporting redesign",
    "training rollout", "accessibility review",
)

DOMAINS = {
    "plain": "product release",
    "reassigned": "support migration",
    "deadline_changed": "quarterly finance",
    "no_deadline": "internal operations",
}

ACTION_VERBS = {
    "plain": ("draft", "review", "publish"),
    "reassigned": ("verify", "update", "test"),
    "deadline_changed": ("reconcile", "prepare", "submit"),
    "no_deadline": ("archive", "organize", "document"),
}
ACTION_OBJECTS = {
    "plain": (
        "release notes", "landing page", "customer email", "rollout checklist",
        "demo script", "product FAQ", "status summary", "training guide",
        "launch banner", "feedback report",
    ),
    "reassigned": (
        "access list", "support queue", "login flow", "backup job",
        "alert settings", "API credentials", "incident timeline",
        "permissions matrix", "import process", "recovery runbook",
    ),
    "deadline_changed": (
        "vendor invoice", "expense ledger", "audit packet", "tax summary",
        "contract register", "compliance export", "budget forecast",
        "purchase order", "payment report", "evidence bundle",
    ),
    "no_deadline": (
        "inventory sheet", "workspace folders", "contact directory",
        "equipment register", "knowledge base", "maintenance log",
        "project backlog", "onboarding notes", "asset catalog", "handover guide",
    ),
}

# Each family is assigned to exactly one split and has two paraphrase forms.
# The four styles for each case type are disjoint across train/dev/test.
FORMS: dict[str, tuple[tuple[str, str], ...]] = {
    "plain": (
        (
            "For {project}, {owner} owns the next step: {action}, due {deadline}. "
            "{distractor_owner} has a separate item, {distractor_action}, due {distractor_deadline}.",
            "The {project} handoff is straightforward: {owner} will {action} by {deadline}. "
            "{distractor_owner}'s separate next step is to {distractor_action} by {distractor_deadline}.",
        ),
        (
            "On {project}, {owner} is responsible; the next step is to {action}, due {deadline}. "
            "{distractor_owner} owns a different item, {distractor_action}, due {distractor_deadline}.",
            "Keep the next {project} step with {owner}: they need to {action} by {deadline}. "
            "Separately, {distractor_owner} will {distractor_action} by {distractor_deadline}.",
        ),
        (
            "{owner} is on point for {project} and will {action} by {deadline}. "
            "{distractor_owner} is handling another task, {distractor_action}, due {distractor_deadline}.",
            "For the {project} task, the owner is {owner}; their next action is to {action}, with a due date of {deadline}. "
            "{distractor_owner} has a separate task to {distractor_action} by {distractor_deadline}.",
        ),
        (
            "The current plan for {project}: {owner} will {action} no later than {deadline}. "
            "{distractor_owner}'s unrelated item is {distractor_action}, due {distractor_deadline}.",
            "{owner} has the next move on {project}, to {action} by {deadline}. "
            "For a different item, {distractor_owner} will {distractor_action} by {distractor_deadline}.",
        ),
    ),
    "reassigned": (
        (
            "For {project}, {prior_owner} was originally assigned to {action}. "
            "We've reassigned it: {owner} is responsible now and will {action} by {deadline}. "
            "{distractor_owner} separately owns {distractor_action}, due {distractor_deadline}.",
            "The first plan put {prior_owner} on {project} to {action}, but the final owner is {owner}. "
            "{owner} will take that next step by {deadline}. {distractor_owner} has separate work, "
            "{distractor_action}, due {distractor_deadline}.",
        ),
        (
            "Ownership of {project} moved from {prior_owner} to {owner}; {owner} now needs to {action} by {deadline}. "
            "{distractor_owner} is handling a different item, {distractor_action}, due {distractor_deadline}.",
            "We changed the assignment for {project}: {prior_owner} was first, and {owner} is taking over to {action}. "
            "The current due date is {deadline}. {distractor_owner} owns separate work, "
            "{distractor_action}, by {distractor_deadline}.",
        ),
        (
            "Update on {project}: {prior_owner} was the initial owner for {action}; {owner} is the final owner. "
            "They will {action} by {deadline}. {distractor_owner} is taking {distractor_action} on separate work, "
            "due {distractor_deadline}.",
            "The earlier handoff assigned {project} to {prior_owner}, but it has since moved to {owner}. "
            "{owner} will now {action} by {deadline}; {distractor_owner} has a separate task, "
            "{distractor_action}, by {distractor_deadline}.",
        ),
        (
            "We moved the {project} next step from {prior_owner} to {owner}. "
            "{owner} will now {action} by {deadline}. {distractor_owner} has a different task, "
            "{distractor_action}, due {distractor_deadline}.",
            "Although {prior_owner} was named first for {project}, {owner} has taken over. "
            "The next action is for {owner} to {action} by {deadline}; {distractor_owner} separately handles "
            "{distractor_action} by {distractor_deadline}.",
        ),
    ),
    "deadline_changed": (
        (
            "For {project}, {owner} will {action}. We initially set {old_deadline}, but the deadline has changed to "
            "{deadline}. {distractor_owner} owns separate work, {distractor_action}, due {distractor_deadline}.",
            "The first due date for {owner}'s {project} task, to {action}, was {old_deadline}. "
            "The new and current deadline is {deadline}. {distractor_owner} is separately handling "
            "{distractor_action} by {distractor_deadline}.",
        ),
        (
            "A date update for {project}: {owner} still owns the next step, {action}. Replace {old_deadline} with "
            "{deadline}. {distractor_owner}'s separate action is {distractor_action}, due {distractor_deadline}.",
            "The original deadline for {owner} to {action} on {project} was {old_deadline}; it has since moved to "
            "{deadline}. {distractor_owner} has another task, {distractor_action}, by {distractor_deadline}.",
        ),
        (
            "For {project}, {owner} is to {action}; an earlier deadline of {old_deadline} was superseded. "
            "Use {deadline} instead. {distractor_owner} has separate work, {distractor_action}, due {distractor_deadline}.",
            "The owner remains {owner} for {project}. The next step is to {action}; its deadline changed from {old_deadline} "
            "to {deadline}. Separately, {distractor_owner} will {distractor_action} by {distractor_deadline}.",
        ),
        (
            "The date for {project} changed: {owner} will {action}, now due {deadline} rather than {old_deadline}. "
            "{distractor_owner} is responsible for a separate task, {distractor_action}, due {distractor_deadline}.",
            "For {project}, keep {owner} on {action}. The earlier date {old_deadline} is no longer current; "
            "the deadline is {deadline}. {distractor_owner}'s separate next step is {distractor_action} by "
            "{distractor_deadline}.",
        ),
    ),
    "no_deadline": (
        (
            "For {project}, {owner} owns the next step, {action}; no deadline has been set. "
            "{distractor_owner} is separately working on {distractor_action}, also without a due date.",
            "{owner} will take the next step on {project}: {action}. There is no deadline for it yet. "
            "{distractor_owner} has a different task, {distractor_action}, and no due date either.",
        ),
        (
            "The {project} task belongs to {owner}, whose next action is to {action}. The team has not set a date. "
            "{distractor_owner}'s separate task is {distractor_action}, with no date set.",
            "No due date is in the plan for {project}. {owner} is the final owner and will {action}; "
            "{distractor_owner} is handling separate work, {distractor_action}, also with no deadline.",
        ),
        (
            "We have not put a deadline on {project}. {owner} is responsible for the next step, {action}. "
            "{distractor_owner} has a separate undated task, {distractor_action}.",
            "For {project}, {owner} will {action}; the due date is still unset. {distractor_owner} is separately "
            "taking care of {distractor_action}, also without a due date.",
        ),
        (
            "There is no scheduled deadline for {project}. {owner} owns the next action and will {action}. "
            "{distractor_owner} is assigned separate work, {distractor_action}, with no due date either.",
            "The next step on {project} stays with {owner}: {action}. No date has been agreed. "
            "{distractor_owner}'s separate task is {distractor_action}, also not dated.",
        ),
    ),
}


def family_specs() -> dict[str, list[tuple[str, int]]]:
    """Return split -> kind -> (family id, style) assignments."""
    result: dict[str, list[tuple[str, int]]] = {split: [] for split in SPLITS}
    for kind in KINDS:
        result["train"].extend(((f"train_{kind}_a", 0), (f"train_{kind}_b", 1)))
        result["dev"].append((f"dev_{kind}", 2))
        result["test"].append((f"test_{kind}", 3))
    return result


def format_date(day_index: int) -> str:
    start = date(2026, 1, 5)
    value = start + timedelta(days=day_index)
    weekdays = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    months = (
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    )
    return f"{weekdays[value.weekday()]}, {months[value.month - 1]} {value.day}, {value.year}"


def make_scenarios(rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    scenarios: dict[str, list[dict[str, Any]]] = {}
    kind_offsets = {kind: index * 100 for index, kind in enumerate(KINDS)}
    for kind in KINDS:
        actions = [f"{verb} the {obj}" for verb in ACTION_VERBS[kind] for obj in ACTION_OBJECTS[kind]]
        assert len(actions) == 30
        items: list[dict[str, Any]] = []
        for index in range(30):
            action_index = (index * 7 + kind_offsets[kind] // 100 * 3) % len(actions)
            project_index = (index * 11 + kind_offsets[kind] // 100 * 5) % len(PROJECTS)
            action = actions[action_index]
            distractor_action = actions[(action_index + 13) % len(actions)]
            project = f"{DOMAINS[kind]} for {PROJECTS[project_index]}"
            if kind == "reassigned":
                prior_owner, owner, distractor_owner = rng.sample(NAMES, 3)
            else:
                owner, distractor_owner = rng.sample(NAMES, 2)
                prior_owner = None
            day_index = kind_offsets[kind] + index * 4
            deadline = format_date(day_index)
            distractor_deadline = format_date(day_index + 1)
            old_deadline = format_date(day_index - 31) if kind == "deadline_changed" else None
            if kind == "deadline_changed":
                assert old_deadline != deadline and deadline != distractor_deadline
            items.append(
                {
                    "source_index": index,
                    "kind": kind,
                    "owner": owner,
                    "prior_owner": prior_owner,
                    "distractor_owner": distractor_owner,
                    "action": action,
                    "distractor_action": distractor_action,
                    "project": project,
                    "deadline": None if kind == "no_deadline" else deadline,
                    "old_deadline": old_deadline,
                    "distractor_deadline": None if kind == "no_deadline" else distractor_deadline,
                }
            )
        rng.shuffle(items)
        scenarios[kind] = items
    return scenarios


def canonical_output(expected: dict[str, Any]) -> str:
    if expected["deadline"] is None:
        return f"{expected['owner']} will {expected['action']}; no deadline specified."
    return f"{expected['owner']} will {expected['action']} by {expected['deadline']}."


def build_rows() -> tuple[dict[str, list[dict[str, str]]], list[dict[str, Any]]]:
    rng = random.Random(SEED)
    all_scenarios = make_scenarios(rng)
    families = family_specs()
    datasets: dict[str, list[dict[str, str]]] = {split: [] for split in SPLITS}
    metadata: list[dict[str, Any]] = []

    for kind in KINDS:
        split_scenarios = {
            "train": all_scenarios[kind][:20],
            "dev": all_scenarios[kind][20:25],
            "test": all_scenarios[kind][25:30],
        }
        for split in SPLITS:
            selected = split_scenarios[split]
            kind_families = [family for family in families[split] if family[0].startswith(f"{split}_{kind}_") or family[0] == f"{split}_{kind}"]
            assert len(kind_families) == (2 if split == "train" else 1)
            group_records: list[dict[str, Any]] = []
            for local_group, scenario in enumerate(selected):
                if split == "train":
                    family_id, style = kind_families[local_group // 10]
                else:
                    family_id, style = kind_families[0]
                group_id = f"handoff-{split}-{kind}-{local_group + 1:02d}"
                expected = {
                    "owner": scenario["owner"],
                    "action": scenario["action"],
                    "deadline": scenario["deadline"],
                }
                forms = FORMS[kind][style]
                inputs = [PROMPT + form.format(**scenario) for form in forms]
                group_records.append(
                    {
                        "group_id": group_id,
                        "template_family": family_id,
                        "expected": expected,
                        "inputs": inputs,
                    }
                )
            rng.shuffle(group_records)
            for group in group_records:
                output = canonical_output(group["expected"])
                for input_text in group["inputs"]:
                    row = {"input": input_text, "output": output}
                    row_index = len(datasets[split])
                    datasets[split].append(row)
                    metadata.append(
                        {
                            "id": f"handoff-{split}-{row_index + 1:04d}",
                            "split": split,
                            "row": row_index,
                            "group_id": group["group_id"],
                            "template_family": group["template_family"],
                            "expected": dict(group["expected"]),
                        }
                    )

    # Do not shuffle rows separately: each paraphrase pair remains together.
    validate_rows(datasets, metadata)
    return datasets, metadata


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def validate_rows(datasets: dict[str, list[dict[str, str]]], metadata: list[dict[str, Any]]) -> None:
    assert set(datasets) == set(SPLITS)
    assert len(metadata) == sum(EXPECTED_ROWS.values())
    seen_inputs: set[str] = set()
    families_by_split: dict[str, set[str]] = {split: set() for split in SPLITS}
    group_map: dict[str, list[dict[str, Any]]] = {}
    group_kinds: dict[str, str] = {}

    for split in SPLITS:
        rows = datasets[split]
        assert len(rows) == EXPECTED_ROWS[split], (split, len(rows))
        split_metadata = [item for item in metadata if item["split"] == split]
        assert len(split_metadata) == len(rows)
        assert [item["row"] for item in split_metadata] == list(range(len(rows)))
        for item, row in zip(split_metadata, rows):
            assert set(row) == {"input", "output"}
            assert isinstance(row["input"], str) and isinstance(row["output"], str)
            assert row["input"].startswith(PROMPT)
            assert len(row["input"].split()) <= MAX_INPUT_WORDS, (split, item["id"], len(row["input"].split()))
            normalized = normalize(row["input"])
            assert normalized not in seen_inputs, f"duplicate input {item['id']}"
            seen_inputs.add(normalized)
            assert set(item) == {"id", "split", "row", "group_id", "template_family", "expected"}
            assert item["expected"]["deadline"] is None or isinstance(item["expected"]["deadline"], str)
            assert set(item["expected"]) == {"owner", "action", "deadline"}
            assert row["output"] == canonical_output(item["expected"])
            families_by_split[split].add(item["template_family"])
            group_map.setdefault(item["group_id"], []).append({"meta": item, "row": row})
            kind = item["group_id"].split("-")[2]
            assert kind in KINDS
            group_kinds[item["group_id"]] = kind

    assert families_by_split["train"].isdisjoint(families_by_split["dev"])
    assert families_by_split["train"].isdisjoint(families_by_split["test"])
    assert families_by_split["dev"].isdisjoint(families_by_split["test"])
    assert len(group_map) == sum(EXPECTED_GROUPS.values())
    group_split_counts = {split: 0 for split in SPLITS}
    family_split: dict[str, str] = {}
    kind_counts = {split: {kind: 0 for kind in KINDS} for split in SPLITS}
    for group_id, pair in group_map.items():
        assert len(pair) == 2, (group_id, len(pair))
        first, second = pair
        assert first["meta"]["split"] == second["meta"]["split"]
        assert first["meta"]["template_family"] == second["meta"]["template_family"]
        assert first["meta"]["expected"] == second["meta"]["expected"]
        split = first["meta"]["split"]
        family = first["meta"]["template_family"]
        assert family not in family_split or family_split[family] == split
        family_split[family] = split
        group_split_counts[split] += 1
        kind_counts[split][group_kinds[group_id]] += 1
    assert group_split_counts == EXPECTED_GROUPS
    assert kind_counts == {
        "train": {kind: 20 for kind in KINDS},
        "dev": {kind: 5 for kind in KINDS},
        "test": {kind: 5 for kind in KINDS},
    }
    assert len(family_split) == 16


def json_bytes(value: Any, *, indent: int | None = None) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=indent) + "\n").encode("utf-8")


def build_criteria() -> dict[str, Any]:
    return {
        "purpose": "exploratory synthetic benchmark; not production accuracy",
        "prompt_exact": PROMPT,
        "split_counts": EXPECTED_ROWS,
        "scenario_groups_per_split": EXPECTED_GROUPS,
        "case_balance": {
            "plain": "20 train, 5 dev, 5 test scenario groups",
            "reassigned_owner": "20 train, 5 dev, 5 test scenario groups",
            "changed_deadline": "20 train, 5 dev, 5 test scenario groups",
            "no_deadline": "20 train, 5 dev, 5 test scenario groups",
            "paraphrases_per_group": 2,
            "template_families": 16,
        },
        "input_limit": {
            "maximum_whitespace_words_including_prompt": MAX_INPUT_WORDS,
            "tokenizer_audit_required_before_training": True,
            "rationale": "The generator has no model dependency; verify the pinned FLAN-T5 tokenizer stays within 128 tokens before training.",
        },
        "rubric": {
            "fields": ["owner", "action", "deadline"],
            "accepted_sentence_regex": r"^([A-Za-z]+) will (.+?)(?: by ([^.;]+)|; no deadline specified)\.$",
            "field_matching": "The entire output must match accepted_sentence_regex. Compare owner and action after NFC, casefold, and whitespace normalization; deadline must exactly equal the canonical expected date, case-sensitively. When expected is null, only the explicit no-deadline branch is accepted. Do not infer omitted information.",
            "uncertainty": "If the entire output does not match the canonical pattern, mark all three fields false/uncertain and set deadline_unknown; unrecognized paraphrases are conservatively incorrect. Ambiguous/multiple values are also uncertain.",
            "all_three": "One prediction receives all_three only when owner, action, and deadline are all correct under the canonical parser.",
            "invented_deadline": "Count a known invented deadline only when the canonical grammar parses a specific date/time or due date on an expected-null example. A non-parsing output is deadline_unknown and cannot establish that no deadline was invented.",
            "no_deadline_correctness": "An omitted deadline is not correct; expected-null predictions must match the explicit canonical no-deadline branch.",
            "unknown_deadline_audit": "Manually inspect every deadline_unknown prediction on expected-null examples for a specific date, time, or asserted due date. Report unknown counts separately; unresolved unknowns block candidate status. Never claim zero hallucinated deadlines from parser counts alone.",
        },
        "comparison_and_decision": {
            "base_model": "google/flan-t5-small",
            "base_revision": "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab",
            "same_prompt_for_base_and_adapter": True,
            "deterministic_decode": {"do_sample": False, "num_beams": 1, "max_new_tokens": 64},
            "primary_metric": "all_three correct count / 40 locked test examples",
            "dev_selection": {
                "sort_order": ["all_three descending", "known_invented_deadline ascending", "uncertain ascending"],
                "stable_tie_break": "keep the initial configuration",
            },
            "report_also": ["owner correct count", "action correct count", "deadline correct count", "known invented-deadline error count", "deadline_unknown count", "manual audit notes for deadline_unknown expected-null cases", "per-example predictions"],
            "minimum_test_examples": 40,
            "adapter_candidate_requires": [
                "adapter all_three count is strictly greater than base all_three count on the locked test",
                "adapter known invented-deadline error count is no greater than base on the locked test",
                "manually inspect every deadline_unknown prediction on expected-null examples; unresolved cases block candidate status",
            ],
            "tie_or_loss_or_small_sample": "Keep the general trainer defaults; do not promote this recipe based on this result.",
            "test_policy": "Use dev only for the single permitted recipe decision. Do not inspect test for tuning, then keep prompt, labels, rubric, data, and acceptance criteria unchanged through the final comparison.",
        },
        "initial_training_config": {
            "steps": 300,
            "learning_rate": 5e-5,
            "lora_r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "target_modules": ["q", "v"],
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "device": "cpu",
            "precision": "fp32",
            "seed": SEED,
        },
        "one_alternative_if_dev_has_no_gain": {
            "max_attempts": 1,
            "condition": "Only after the initial run completes, and only when adapter all_three on dev is not greater than base all_three on dev.",
            "single_change": "learning_rate",
            "steps": 300,
            "learning_rate": 5e-4,
            "keep_other_initial_config_values": True,
            "do_not_sweep": True,
        },
        "synthetic_data_notice": "All conversations are generated by this script; the data do not represent production usage or production accuracy.",
    }


def build_files() -> dict[str, bytes]:
    datasets, metadata = build_rows()
    file_bytes: dict[str, bytes] = {
        f"{split}.jsonl": b"".join(json_bytes(row) for row in datasets[split])
        for split in SPLITS
    }
    file_bytes["metadata.json"] = json_bytes(metadata, indent=2)
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in file_bytes.items()}
    frozen = {
        "schema_version": 1,
        "seed": SEED,
        "sha256": hashes,
        "criteria": build_criteria(),
    }
    file_bytes["frozen.json"] = json_bytes(frozen, indent=2)
    return file_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="directory for generated files (defaults to this recipe directory)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate existing generated files without writing")
    mode.add_argument("--force", action="store_true", help="explicitly replace generated output files")
    args = parser.parse_args()

    try:
        generated = build_files()
        output_dir = args.output_dir.resolve()
        if args.check:
            errors = []
            for name, expected in generated.items():
                path = output_dir / name
                if not path.is_file():
                    errors.append(f"missing {path}")
                elif path.read_bytes() != expected:
                    errors.append(f"content or frozen hash differs: {path}")
            if errors:
                raise ValueError("\n".join(errors))
            print("OK: 160 train, 40 dev, 40 test rows; 120 scenario groups; 16 split-disjoint template families; hashes and validation pass.")
            return 0

        existing = [output_dir / name for name in generated if (output_dir / name).exists()]
        if existing and not args.force:
            paths = "\n".join(str(path) for path in existing)
            raise FileExistsError(f"refusing to overwrite generated files without --force:\n{paths}")
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, content in generated.items():
            (output_dir / name).write_bytes(content)
        print(f"Generated and validated handoff data in {output_dir}.")
        print("Rows: train=160, dev=40, test=40; groups=80/20/20; each group has two paraphrases.")
        print("Input limit: at most 75 whitespace words including the fixed prompt; run the pinned-tokenizer audit before training.")
        return 0
    except (AssertionError, FileExistsError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
