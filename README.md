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
