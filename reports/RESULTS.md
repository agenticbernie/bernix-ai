# Measured acceptance — 2026-12-21

Executed from Codex CLI using a real MCP Streamable HTTP client, real FLAN-T5 weights, and fresh Python inference processes. **No Dot session or Altare deployment has been tested.**

## Final Docker run

- Container source hash checked against workspace before testing.
- Runtime cgroup: memory.max = 4,294,967,296 bytes; cpu.max = `125000 100000` (1.25 CPU). Swap disabled.
- Base parameters: 76,961,152; trainable LoRA parameters: 344,064. Both base and base+adapter asserted below 100M.
- CPU FP32, batch 1, 5 steps, no intermediate eval/save.
- Training/loading/saving timer: 3.734 seconds (starts after imports; cached weights).
- Complete subprocess train + fresh-process reload pipeline: 33.654 seconds.
- Peak training process RSS: 751.8 MiB.
- Sampled API + child combined RSS peak: 827.5 MiB; sampling is not an exact cgroup peak.
- Maximum observed get_job latency while polling: 68.2 ms.
- Downloaded ZIP: 1,918,496 bytes. Contains safetensors, adapter configuration, tokenizer, manifest. ZIP extracted and loaded in another process; LoRA B matrices confirmed nonzero after training.
- Image size: 2.11 GiB, excluding model cache and persistent data.
- Persistent volume storage marker survived container restart.

Raw evidence: [container result](container-acceptance.json), [limits](container-limits.json), [resources](container-resources.json), [restart](container-restarted.json).

The local filesystem is not constrained to 15 GiB. The actual Altare quota, app slot and persistent mount remain unverified. Container tests used a cached model offline; initial model download is a separate operational cost in time/disk, not a paid service provisioned here.

## Other passing checks

- Both fixtures trained for 5 steps and generated from unseen input after fresh-process reload: [fixture evidence](fixtures.json). Calculus 1 is only one fixture; API accepts general input/output JSONL.
- Real HTTP MCP: authenticated ping, all six tools, malformed data rejection, wrong revision, explicit approval, same-preview idempotency, active-job exclusion, cancellation, wrong-owner access for job/cancel/artifact/start.
- Artifact unavailable before successful reload; downloaded archive contains the required adapter config; invalid/expired download capabilities and wrong authenticated owner rejected.
- Completed jobs survive restart. Crash during a job marks it interrupted; child process death checked. Timeout marks timed_out. [Recovery evidence](recovery.json).
- Seven OAuth validation unit tests passed, including invalid signature, issuer/audience/scope, expiry and production rejection of development tokens. [Auth evidence](auth-tests.json). These are not live OAuth-provider or ChatGPT interoperability tests.
- Final local end-to-end report: [acceptance](acceptance.json). Lint (undefined/unused symbols) and Python compilation passed.

## Quality and deployment limits

Smoke is an execution/reload gate only. Example generated output from the downloaded ticket adapter: `Ticket: I need help changing my password.`. It does not produce the intended classification label, so no quality claim is made. Five examples/five steps are not a useful production classifier benchmark; review task-specific held-out examples before using trained outputs.

GitHub code is ready for the user's GitHub → Altare connection workflow. Before claiming Dot-only/beta-ready, configure a real OAuth provider, connect the actual HTTPS app, verify account quota/persistent storage across redeploy, and invoke ping plus the approval/training workflow from Dot. No anonymous training endpoint, PDF upload or ChatGPT file-ID fetching is enabled.
