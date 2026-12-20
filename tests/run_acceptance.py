"""Real HTTP MCP acceptance including actual model training. No model mocks."""

import asyncio, json, os, subprocess, sys, time, zipfile, io
from pathlib import Path
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcp_acceptance as checks


async def run():
    env = os.environ.copy()
    env.update(
        BERNIX_TOKENS_JSON=json.dumps({"local-test-a": "alice", "local-test-b": "bob"}),
        BERNIX_PUBLIC_URL="http://127.0.0.1:18765",
        BERNIX_ARTIFACT_TTL="2",
        BERNIX_DATA_DIR=str(Path("var/acceptance").resolve()),
    )

    def start(extra={}):
        log = open("reports/acceptance-server.log", "a")
        return subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "bernix.app:app", "--port", "18765"],
            env=env | extra,
            stdout=log,
            stderr=log,
        )

    async def ready():
        async with httpx.AsyncClient() as h:
            for _ in range(100):
                try:
                    if (
                        await h.get(
                            "http://127.0.0.1:18765/.well-known/oauth-protected-resource"
                        )
                    ).status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.1)
        raise RuntimeError("startup failed")

    proc = start()
    try:
        await ready()
        await checks.main()

        async def success(c):
            p = checks.data(
                await c.call_tool(
                    "prepare_dataset",
                    {"jsonl": Path("fixtures/math_hints.jsonl").read_text()},
                )
            )
            j = checks.data(
                await c.call_tool(
                    "start_training",
                    {
                        "preview_id": p["preview_id"],
                        "revision": p["revision"],
                        "approved": True,
                    },
                )
            )
            latencies = []
            for _ in range(600):
                start_time = time.monotonic()
                state = checks.data(
                    await c.call_tool("get_job", {"job_id": j["job_id"]})
                )
                latencies.append(time.monotonic() - start_time)
                if state["status"] not in ["queued", "running"]:
                    break
                await asyncio.sleep(0.2)
            assert state["status"] == "succeeded", state
            artifact = checks.data(
                await c.call_tool("get_artifact", {"job_id": j["job_id"]})
            )
            assert artifact["manifest"]["reload_verified"]
            assert artifact["manifest"]["steps"] == 5
            async with httpx.AsyncClient() as h:
                download = await h.get(artifact["url"])
                assert download.status_code == 200
                names = zipfile.ZipFile(io.BytesIO(download.content)).namelist()
                assert (
                    "adapter_config.json" in names
                    and "adapter_model.safetensors" in names
                )
                assert (
                    await h.get(
                        artifact["url"],
                        headers={"Authorization": "Bearer local-test-b"},
                    )
                ).status_code == 404
                assert (
                    await h.get("http://127.0.0.1:18765/artifacts/invalid")
                ).status_code == 404
            await asyncio.sleep(2.1)
            async with httpx.AsyncClient() as h:
                assert (await h.get(artifact["url"])).status_code == 404
            return {
                "expired_download_rejected": True,
                "job_id": j["job_id"],
                "manifest": artifact["manifest"],
                "max_status_latency_seconds": max(latencies),
                "download_members": names,
            }

        result = await checks.session("local-test-a", success)
        proc.terminate()
        proc.wait(timeout=10)
        proc = start()
        await ready()

        async def persisted(c):
            assert (
                checks.data(await c.call_tool("get_job", {"job_id": result["job_id"]}))[
                    "status"
                ]
                == "succeeded"
            )

        await checks.session("local-test-a", persisted)
        result["restart_persistence"] = True
        Path("reports/acceptance.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    finally:
        proc.terminate()
        proc.wait(timeout=10)


asyncio.run(run())
