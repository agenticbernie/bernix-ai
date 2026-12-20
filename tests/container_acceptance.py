"""Run against the real Docker server bound to localhost:18765."""

import asyncio, json, time
from pathlib import Path
import httpx
from mcp_acceptance import session, data, main as security_checks


async def main():
    await security_checks()

    async def train(c):
        p = data(
            await c.call_tool(
                "prepare_dataset",
                {"jsonl": Path("fixtures/ticket_classification.jsonl").read_text()},
            )
        )
        j = data(
            await c.call_tool(
                "start_training",
                {
                    "preview_id": p["preview_id"],
                    "revision": p["revision"],
                    "approved": True,
                },
            )
        )
        latency = []
        for _ in range(1500):
            t = time.monotonic()
            state = data(await c.call_tool("get_job", {"job_id": j["job_id"]}))
            latency.append(time.monotonic() - t)
            if state["status"] not in ["queued", "running"]:
                break
            await asyncio.sleep(0.2)
        assert state["status"] == "succeeded", state
        a = data(await c.call_tool("get_artifact", {"job_id": j["job_id"]}))
        assert a["manifest"]["reload_verified"]
        async with httpx.AsyncClient() as h:
            download = await h.get(a["url"])
            assert download.status_code == 200
        import tempfile, zipfile, io, subprocess, sys
        from safetensors.numpy import load_file
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            zipfile.ZipFile(io.BytesIO(download.content)).extractall(directory)
            tensors = load_file(str(Path(directory) / "adapter_model.safetensors"))
            assert any(
                np.any(value != 0) for key, value in tensors.items() if "lora_B" in key
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "bernix.infer",
                    directory,
                    "Ticket: I need help changing my password.",
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            )
            replay = json.loads(result.stdout.splitlines()[-1])
        report = {
            "downloaded_zip_replay": replay,
            "lora_B_weights_updated": True,
            "manifest": a["manifest"],
            "status_max_latency_seconds": max(latency),
            "download_bytes": len(download.content),
        }
        Path("reports/container-acceptance.json").write_text(
            json.dumps(report, indent=2)
        )
        print(json.dumps(report, indent=2))

    await session("local-test-a", train)


asyncio.run(main())
