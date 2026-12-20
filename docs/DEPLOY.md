# Altare deployment gate

Use one Python app, one Uvicorn worker, Dockerfile, `$PORT`. Do not provision another service or change the plan. The specified budget is 4 GiB RAM, 1.25 vCPU, 15 GiB disk, one app slot. No Altare account quota or mount has been inspected in this workspace.

Before starting: attach the existing persistent volume at `/data`. Set `BERNIX_DATA_DIR=/data/bernix` and `HF_HOME=/data/huggingface`. Restart the app and check the storage marker and jobs persist. A successful write probe proves write access only; it does not prove the provider preserves the volume across redeploy. Do not open beta until this is checked in the actual app.

Production settings:

- `BERNIX_ENV=production`
- `BERNIX_PUBLIC_URL=https://your-app.example`
- `BERNIX_OAUTH_ISSUER`: external OAuth provider issuer
- `BERNIX_OAUTH_JWKS_URL`: provider's HTTPS JWKS endpoint
- `BERNIX_OAUTH_AUDIENCE`: resource identifier matching token audience
- Access tokens must have `sub`, `iss`, `aud`, `exp`, and scope `bernix:train`.

Use an OAuth 2.1 provider supporting authorization code + PKCE and ChatGPT's configured redirect and client registration method. Bernix validates RS256 access tokens and publishes protected-resource metadata; it does not implement a login UI or authorization server. Provider setup and end-to-end OAuth have not been verified. Development bearer tokens are disabled in production.

Connect the HTTPS `/mcp/` endpoint through ChatGPT custom MCP with OAuth. Invoke `ping` from Dot itself, then preview → user approval → train → poll → private artifact. A CLI MCP test is not a Dot test. Never disable authentication to connect Dot. PDF attachments remain unsupported until actual attachment delivery from Dot is verified.

Private artifact URLs are bearer capabilities expiring after 15 minutes and on service restart. Do not forward them. App data is not served statically. Run a single instance; startup takes a filesystem lock and marks unfinished jobs interrupted. Linux child processes die with the API parent.

Keep disk below 15 GiB: the server limits datasets to 1 MB / 1000 rows; model cache and artifacts still consume persistent storage. Back up SQLite and artifacts securely during a stopped maintenance window. Delete expired/unneeded datasets and artifacts only under an explicit retention policy; v1 does not delete user data automatically.

References checked 2026-12-21:
- https://developers.openai.com/plugins/build/auth
- https://developers.openai.com/api/docs/guides/custom-mcp-server
- https://docs.altare.gg/platform/plans

Provider marketing quotas differ from the supplied app quota. Use the actual Altare app allocation, not public pricing, for acceptance.

Local resource acceptance (Docker daemon required; first run the local tests to cache model weights):

```bash
bash scripts/verify_container.sh
```

This builds the actual image, runs a single container with `--memory=4g --memory-swap=4g --cpus=1.25`, uses the cached model offline, trains through a real MCP client, downloads and replays the ZIP, and checks the volume marker after container restart. The test binds only localhost and cleans up its own container/volume. It does not provision Altare or emulate a 15 GiB filesystem quota. `python -m bernix.preflight` reports actual runtime limits and disk space; compare its storage marker after deployment and restart.
