import asyncio, json, os, sys, subprocess
from pathlib import Path
import httpx
from mcp_acceptance import session, data

env = os.environ.copy() | {
    "BERNIX_TOKENS_JSON": json.dumps({"local-test-a": "alice"}),
    "BERNIX_DATA_DIR": str(Path("var/recovery").resolve()),
}


def server(timeout):
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "bernix.app:app", "--port", "18765"],
        env=env | {"BERNIX_JOB_TIMEOUT": str(timeout)},
        stdout=open("reports/recovery-server.log", "a"),
        stderr=subprocess.STDOUT,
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
    raise RuntimeError("not ready")


async def create(c):
    p = data(
        await c.call_tool(
            "prepare_dataset",
            {
                "jsonl": Path("fixtures/ticket_classification.jsonl").read_text(),
                "max_steps": 1000,
            },
        )
    )
    args = {"preview_id": p["preview_id"], "revision": p["revision"], "approved": True}
    assert (await c.call_tool("start_training", args | {"approved": False})).isError
    j = data(await c.call_tool("start_training", args))
    p2 = data(
        await c.call_tool(
            "prepare_dataset", {"jsonl": Path("fixtures/math_hints.jsonl").read_text()}
        )
    )
    assert (
        await c.call_tool(
            "start_training",
            {
                "preview_id": p2["preview_id"],
                "revision": p2["revision"],
                "approved": True,
            },
        )
    ).isError
    return j["job_id"]


async def main():
    proc = server(600)
    try:
        await ready()
        jid = await session("local-test-a", create)
        import psutil

        descendants = psutil.Process(proc.pid).children(recursive=True)
        proc.kill()
        proc.wait()
        await asyncio.sleep(2)
        for child in descendants:
            assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE, (
                child.pid
            )
        proc = server(1)
        await ready()

        async def interrupted(c):
            assert (
                data(await c.call_tool("get_job", {"job_id": jid}))["status"]
                == "interrupted"
            )

        await session("local-test-a", interrupted)
        timed = await session("local-test-a", create)

        async def timeout(c):
            for _ in range(100):
                s = data(await c.call_tool("get_job", {"job_id": timed}))
                if s["status"] == "timed_out":
                    return
                await asyncio.sleep(0.1)
            raise AssertionError(s)

        await session("local-test-a", timeout)
        print(
            json.dumps(
                {
                    "crash_restart": "interrupted",
                    "timeout": "timed_out",
                    "single_job_gate": True,
                    "approval_gate": True,
                }
            )
        )
    finally:
        proc.terminate()
        proc.wait(timeout=10)


asyncio.run(main())
