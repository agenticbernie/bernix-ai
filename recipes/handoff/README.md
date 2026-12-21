# English handoff recipe data

This directory contains a small, **synthetic and exploratory** text-to-text recipe: turn a short English work conversation into one natural handoff sentence preserving the final owner, next action, and deadline. If no deadline was given, the sentence must say so explicitly. These examples do not represent production usage and cannot establish production accuracy.

## Fixed task contract

Every input starts with this exact prompt:

```text
Write one handoff sentence stating the final owner, next action, and deadline. If no deadline is given, say no deadline specified.
Conversation:
```

Training outputs use one of these canonical forms:

```text
{owner} will {action} by {deadline}.
{owner} will {action}; no deadline specified.
```

The second form is used only when the conversation supplies no deadline. The conversations contain distractor owners/actions and, where applicable, unrelated dates. Scenario types are balanced: plain cases, reassigned owners, changed deadlines, and no-deadline cases. The last three exercise changes or missing information without asking the model to infer anything absent from the conversation.

## Frozen corpus and splits

| Split | JSONL rows | Scenario groups | Groups per case type |
| --- | ---: | ---: | ---: |
| Train | 160 | 80 | 20 |
| Dev | 40 | 20 | 5 |
| Test | 40 | 20 | 5 |
| **Total** | **240** | **120** | **30** |

Each scenario has exactly two paraphrases kept in one split. The 16 template families are also split-disjoint: eight train families and four each for dev and test. Group IDs and family IDs in the metadata make these constraints auditable. The test examples are a locked holdout; use dev for the single recipe decision and do not tune prompts, labels, criteria, or data after looking at test results.

`train.jsonl`, `dev.jsonl`, and `test.jsonl` contain only `input` and `output` string fields. `metadata.json` is a separate list, aligned by zero-based `row`, with records shaped as:

```json
{"id":"handoff-train-0001","split":"train","row":0,"group_id":"handoff-train-plain-16","template_family":"train_plain_b","expected":{"owner":"Olivia","action":"review the demo script","deadline":"Tuesday, January 13, 2026"}}
```

`expected.deadline` is either the exact date string or JSON `null`. Do not send metadata, frozen criteria, or dev/test rows to the training data endpoint. `frozen.json` pins seed 42, SHA-256 hashes of all three JSONL files and the metadata, the rubric, the predeclared acceptance rule, and the proposed training configuration.

## Generation and validation

From the repository root, using Python's standard library only:

```bash
python3 recipes/handoff/generate.py --check
# Optional reproduction into a new directory, never over the frozen corpus:
python3 recipes/handoff/generate.py --output-dir var/handoff-data-reproduction
```

The generator is deterministic with seed 42. It refuses to overwrite any existing generated file unless `--force` is explicitly supplied. `--check` performs no writes; it regenerates in memory and verifies the checked-in bytes against the fixed seed, counts, schema, hashes, group/family separation, duplicate inputs, canonical outputs, exact prompt, and a limit of 75 whitespace-separated words per input. Run the consumer's real pinned-tokenizer audit before training to confirm the FLAN-T5 128-token truncation limit; the word-count check is only a cheap corpus guard.

To intentionally rebuild files in another directory, pass `--output-dir /path/to/new-directory`. Keep any model artifacts, logs, and run-specific results outside this directory.

## Frozen rubric and decision rule

The acceptance rubric is recorded in `frozen.json` before training. An output is parseable only if the **entire sentence** matches:

```regex
^([A-Za-z]+) will (.+?)(?: by ([^.;]+)|; no deadline specified)\.$
```

Compare owner and action after NFC, case-folding, and whitespace normalization. Deadline must exactly match the expected canonical date, case-sensitively; the null case must use the explicit no-deadline branch. A nonmatching or ambiguous output makes all three fields uncertain/incorrect and sets `deadline_unknown`. Unknown paraphrases are not rescued by interpretation.

The primary measure is `all_three` correct count out of all 40 locked test rows. Also report each field, known invented-deadline errors, `deadline_unknown` counts, and per-example predictions. A known invented deadline is countable only when the canonical grammar parses a specific date/time or due date on a null-deadline example. Therefore, a zero parser-count is **not evidence of zero hallucinations** when predictions are unparsed. Manually inspect every `deadline_unknown` output for a no-deadline example; keep unknown counts and audit notes visible, and do not claim zero hallucinations from parser counts alone. Unresolved unknowns block candidate status.

Select on dev by descending `all_three`, then ascending known invented-deadline count, then ascending uncertain count; a stable tie keeps the initial configuration. The sole permitted alternative is one run at learning rate `5e-4` (same 300 steps and other settings) only if the initial adapter has no dev `all_three` gain over base. On test, an adapter is only a candidate if it beats base on `all_three`, has no increase in known invented deadlines, and all null-deadline unknowns have been manually inspected without unresolved cases. A tie, loss, unresolved uncertainty, or this small synthetic sample is not grounds to change Bernix's general trainer defaults.

Initial exploratory configuration: 300 steps, learning rate `5e-5`, CPU FP32, batch size 1, LoRA `r=8`, alpha 16, dropout 0.05, and `q`/`v` targets. Compare against `google/flan-t5-small` revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` using the same prompt and deterministic decoding (`do_sample=False`, `num_beams=1`, `max_new_tokens=64`). These are predeclared settings, not results; no quality conclusion follows from generating or validating this corpus.
