# Bernix AI

Private text → text CPU LoRA training through MCP. Dot is the intended interface; no frontend, dashboard or upload UI. **Local training/MCP implementation; Dot OAuth and Altare deployment require acceptance in the actual account.**

## Run

Python 3.12, Linux:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cpu
export BERNIX_DATA_DIR="$PWD/var"
export BERNIX_TOKENS_JSON='{"replace-with-a-long-random-token":"your-user-id"}'
.venv/bin/python -m uvicorn bernix.app:app --host 127.0.0.1 --port "${PORT:-8000}" --workers 1 --no-access-log
```

MCP endpoint: `/mcp/`, Bearer authentication. User identity is derived from the validated token, never a caller-supplied owner header. Development tokens are for local clients only. Set `BERNIX_EXTRA_ALLOWED_HOSTS` to exact comma-separated `host[:port]` entries when an internal proxy sends a different Host header; wildcards are rejected. `BERNIX_PUBLIC_URL` stays allowlisted and DNS rebinding protection remains enabled. Configure proxies to preserve the configured Host; Bernix does not trust arbitrary `X-Forwarded-Host`. See [deployment and OAuth](docs/DEPLOY.md) before exposing the service.

## Dot workflow

Describe the task and paste examples. Dot turns them into JSONL with string `input` and `output` fields, calls `prepare_dataset`, and displays **all** returned examples plus `revision` and `max_steps`. Ask the user to approve that exact revision. Only after approval call `start_training(preview_id, revision, approved=true)`. Poll `get_job`; call `cancel_job` if requested. `get_artifact` returns a private expiring ZIP link only after separate-process reload and unseen-input generation succeed.

Tools: `ping`, `prepare_dataset`, `start_training`, `get_job`, `cancel_job`, `get_artifact`. Five steps is the smoke default; choose up to 1000 steps in the preview for an actual experiment. Inputs and outputs are truncated to 128 tokens; Dot must show this limit with the preview. Longer training is not a quality guarantee. Preview expires after one hour. One global training job at a time; retrying the same approved preview returns the same job. Default timeout: six hours (`BERNIX_JOB_TIMEOUT`). Restart marks unfinished jobs interrupted; completed jobs persist.

Fixtures: [Calculus 1 hints](fixtures/math_hints.jsonl) and [ticket classification](fixtures/ticket_classification.jsonl). Neither constrains the general JSONL API. PDF and ChatGPT file IDs are not accepted as backend download URLs.

## Reuse adapter

Extract the downloaded ZIP, then:

```bash
.venv/bin/python -m bernix.infer /path/to/extracted-adapter 'Your unseen input'
```

Base: `google/flan-t5-small`, pinned revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`. CPU FP32, batch 1; LoRA q/v; safetensors. The manifest records the base revision, dataset hash, parameter counts, timing and peak process RSS. No evaluation or intermediate checkpoint during smoke. Smoke proves execution/reload, not quality.

## Verify

Stop the local server before acceptance tests (they use port 18765):

```bash
.venv/bin/python tests/run_acceptance.py
.venv/bin/python tests/recovery_acceptance.py
```

These use a real MCP Streamable HTTP client and real model weights; first run downloads the model. See [measured results](reports/RESULTS.md). Source licenses and attribution are in [third_party](third_party/README.md).

## Vietnamese argument classification recipe

[Recipe and rubric](recipes/vi_argument/README.md): 120 train / 30 held-out examples, six Vietnamese argument labels, separate group/pair metadata, frozen hashes, real-tokenizer length checks, offline CPU training and deterministic base-vs-adapter comparison. The general MCP JSONL API, approval flow and deployment/security settings are unchanged.

```bash
python3 -m unittest tests.test_argument_recipe -v
.venv/bin/python -m bernix.argument_recipe validate --tokenizer
.venv/bin/python -m bernix.argument_recipe train --steps 120 --output var/vi-argument-new-run
.venv/bin/python -m bernix.argument_recipe compare \
  --adapter var/vi-argument-new-run/adapter --output var/vi-argument-new-comparison
```

Use fresh output directories; weights must already be cached. Run the two-step smoke in the recipe first. See [measured recipe results](reports/VI_ARGUMENT_RESULTS.md), including invalid outputs and Vietnamese vocabulary limitations; a completed training job is not evidence that the adapter improves on the base.

## English work-handoff experiment (offline, opt-in)

[Dataset and frozen protocol](recipes/handoff/README.md): 160 train / 40 dev / 40 locked test synthetic English conversations, separated by scenario group **and template family**. The target is one sentence preserving final owner, next action and deadline, including reassignment, deadline changes and no deadline. Structured gold fields are separate from the general `input`/`output` JSONL. This recipe does not redefine Bernix or change MCP defaults.

From a clean checkout, install the pinned dependencies using the Run section above. The experiment uses the existing pinned public model cache, with telemetry/network disabled. If the cache is empty, provision only the pinned public model once:

```bash
.venv/bin/python -c 'from huggingface_hub import snapshot_download; from bernix.config import MODEL_ID, MODEL_REVISION; snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=["config.json", "generation_config.json", "model.safetensors", "tokenizer*", "spiece.model", "special_tokens_map.json"])'
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
.venv/bin/python -m bernix.handoff_recipe validate --tokenizer
```

Model-free validation is also available with `python3 -m bernix.handoff_recipe validate` and `python3 -m unittest tests.test_handoff_recipe -v`. Never regenerate the frozen corpus after viewing evaluation results.

### Reproduce the capped local workload

Build locally if the image is not already present; nothing is pushed. Use a **fresh** output name for every workload:

```bash
docker build -t bernix-ai:handoff-local .
mkdir -p var
docker run --rm --network none --cpus 1.25 --memory 4g --memory-swap 4g \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD,dst=/app,readonly" \
  --mount "type=bind,src=$PWD/var,dst=/app/var" \
  --mount "type=bind,src=$HOME/.cache/huggingface,dst=/data/huggingface,readonly" \
  bernix-ai:handoff-local python scripts/run_handoff_experiment.py \
  --output var/handoff-new-run
```

The runner executes unit tests, tokenizer validation, two-step smoke, fresh-process reload with exact adapter-tensor checks, 300 steps with existing q/v `r=8` and `5e-5`, then dev comparison. **Only if dev does not improve**, it tries one change (`5e-4`, same 300 steps). It records the dev selection before opening test once. Legacy HTTP/MCP and recovery acceptance tests run in an isolated directory, without overwriting old reports or user data. `workload.json` records actual commands, wall times and cgroup limits/peak memory; logs and weights stay under ignored `var/`.

Individual commands (each output directory must be new):

```bash
.venv/bin/python -m bernix.handoff_recipe train --steps 2 --output var/handoff-smoke
.venv/bin/python -m bernix.handoff_recipe compare --split smoke \
  --adapter var/handoff-smoke/adapter --output var/handoff-smoke-reload
.venv/bin/python -m bernix.handoff_recipe train --steps 300 --output var/handoff-initial
.venv/bin/python -m bernix.handoff_recipe compare --split dev \
  --adapter var/handoff-initial/adapter --output var/handoff-initial-dev
.venv/bin/python -m bernix.handoff_recipe select \
  --comparisons var/handoff-initial-dev --output var/handoff-selection.json
.venv/bin/python -m bernix.handoff_recipe compare --split test \
  --adapter var/handoff-initial/adapter --selection var/handoff-selection.json \
  --output var/handoff-final-test
```

The individual commands alone do not enforce a machine-wide resource quota; use the container for that. `select` accepts the second dev result only after no initial improvement and checks the preregistered configurations. Test comparison requires the selected adapter hash and creates an exclusive `test-opened.json` beside the selection. This is an accidental-reuse guard, not a tamper-proof benchmark service.

The rubric is deliberately conservative: unrecognized sentence forms are retained as **uncertain/incorrect**, with deadline status unknown, not assumed hallucination-free. It can undercount semantically correct paraphrases and reward learned formatting; inspect raw predictions before claiming usefulness. No production-accuracy claim or automatic default promotion is made. See [measured handoff results and limitations](reports/HANDOFF_RESULTS.md).

Measured outcome: the dev-selected adapter reached **14/40 vs 0/40** canonical all-three-correct test sentences, but remains **not recommended as a default or real-use candidate**. The report preserves an initial scoring bug (incorrectly calling “by no deadline specified” a hallucinated date), corrected metrics, and an audit of all no-deadline cases. Actual invented specific dates in those ten cases: **0/10 for both models**. Do not interpret the original parser's eight false-positive flags as real hallucinations.

To audit saved predictions after an implementation correction without retraining, reselecting or rerunning test inference, use a new output directory:

```bash
python3 -m bernix.handoff_recipe rescore \
  --comparison var/handoff-evaluation/test --output var/handoff-rescore-new
```

This preserves the original evidence, checks alignment with every locked example, and records source hashes. It does not authorize changing the frozen rubric or tuning on test.
