import asyncio, json
from pathlib import Path
import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


async def session(token, action):
    async with streamablehttp_client(
        "http://127.0.0.1:18765/mcp/", headers={"Authorization": f"Bearer {token}"}
    ) as streams:
        async with ClientSession(streams[0], streams[1]) as client:
            await client.initialize()
            return await action(client)


def data(result):
    assert not result.isError, result
    return json.loads(result.content[0].text)


async def main():
    async with httpx.AsyncClient() as h:
        assert (await h.post("http://127.0.0.1:18765/mcp/", json={})).status_code == 401

    async def alice(c):
        assert data(await c.call_tool("ping", {}))["ok"]
        names = {t.name for t in (await c.list_tools()).tools}
        for invalid in [
            "",
            "[]",
            '{"input": 123, "output": "x"}',
            '{"input": "x", "output": ""}',
        ]:
            assert (await c.call_tool("prepare_dataset", {"jsonl": invalid})).isError
        assert names == {
            "ping",
            "prepare_dataset",
            "start_training",
            "get_job",
            "cancel_job",
            "get_artifact",
        }
        p = data(
            await c.call_tool(
                "prepare_dataset",
                {"jsonl": Path("fixtures/ticket_classification.jsonl").read_text()},
            )
        )
        assert (
            await c.call_tool(
                "start_training",
                {"preview_id": p["preview_id"], "revision": "wrong", "approved": True},
            )
        ).isError
        args = {
            "preview_id": p["preview_id"],
            "revision": p["revision"],
            "approved": True,
        }
        j = data(await c.call_tool("start_training", args))
        assert data(await c.call_tool("start_training", args))["job_id"] == j["job_id"]

        async def bob(b):
            for tool in ["get_job", "cancel_job", "get_artifact"]:
                assert (await b.call_tool(tool, {"job_id": j["job_id"]})).isError
            assert (await b.call_tool("start_training", args)).isError

        await session("local-test-b", bob)
        assert (await c.call_tool("get_artifact", {"job_id": j["job_id"]})).isError
        data(await c.call_tool("cancel_job", {"job_id": j["job_id"]}))
        for _ in range(100):
            state = data(await c.call_tool("get_job", {"job_id": j["job_id"]}))
            if state["status"] == "cancelled":
                break
            await asyncio.sleep(0.2)
        assert state["status"] == "cancelled", state
        print(
            json.dumps(
                {
                    "mcp_client": "real Streamable HTTP",
                    "auth": True,
                    "wrong_owner": True,
                    "revision_gate": True,
                    "idempotency": True,
                    "cancel": state["status"],
                }
            )
        )

    await session("local-test-a", alice)


if __name__ == "__main__":
    asyncio.run(main())
