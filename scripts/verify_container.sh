#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
name="bernix-acceptance-$$"
volume="${name}-data"
cache="${HF_HOME:-$HOME/.cache/huggingface}"
cleanup() {
  docker logs "$name" > reports/container-server.log 2>&1 || true
  docker rm -f "$name" >/dev/null 2>&1 || true
  docker volume rm "$volume" >/dev/null 2>&1 || true
}
trap cleanup EXIT
mkdir -p reports
docker build -t bernix-ai:v1-local . > reports/docker-build-final.log 2>&1
docker volume create "$volume" >/dev/null
docker run -d --name "$name" --memory=4g --memory-swap=4g --cpus=1.25 \
  -p 127.0.0.1:18765:8000 \
  --mount "type=volume,src=$volume,dst=/data" \
  --mount "type=bind,src=$cache,dst=/model-cache,readonly" \
  -e HF_HOME=/model-cache -e HF_HUB_OFFLINE=1 \
  -e BERNIX_PUBLIC_URL=http://127.0.0.1:18765 \
  -e 'BERNIX_TOKENS_JSON={"local-test-a":"alice","local-test-b":"bob"}' \
  bernix-ai:v1-local >/dev/null
ready() {
  .venv/bin/python - <<'PY'
import time,urllib.request
for _ in range(100):
    try:
        urllib.request.urlopen('http://127.0.0.1:18765/.well-known/oauth-protected-resource', timeout=1)
        break
    except Exception: time.sleep(.2)
else: raise SystemExit('container failed to start')
PY
}
ready
local_hash=$(sha256sum bernix/app.py | cut -d ' ' -f 1)
container_hash=$(docker exec "$name" sha256sum /app/bernix/app.py | cut -d ' ' -f 1)
if [[ "$local_hash" != "$container_hash" ]]; then
  echo 'Image source does not match workspace' >&2
  exit 1
fi
.venv/bin/python tests/container_acceptance.py > reports/container-acceptance.log 2>&1
docker exec "$name" python -m bernix.preflight > reports/container-resources.json
docker inspect --format '{"memory_bytes":{{.HostConfig.Memory}},"nano_cpus":{{.HostConfig.NanoCpus}}}' "$name" > reports/container-limits.json
docker image inspect --format '{"image_bytes":{{.Size}}}' bernix-ai:v1-local > reports/container-image.json
docker restart "$name" >/dev/null
ready
docker exec "$name" python -m bernix.preflight > reports/container-restarted.json
.venv/bin/python - <<'PY'
import json
from pathlib import Path
before=json.loads(Path('reports/container-resources.json').read_text())
after=json.loads(Path('reports/container-restarted.json').read_text())
assert before['storage_marker']==after['storage_marker']
print('Docker MCP training, downloaded ZIP replay, and persistent-volume restart passed.')
PY
