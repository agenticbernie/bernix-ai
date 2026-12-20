from contextvars import ContextVar
from contextlib import asynccontextmanager, contextmanager
import json
import os
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
import psutil
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from urllib.parse import urlparse

from .config import (
    ARTIFACT_DIR,
    ARTIFACT_TTL,
    DATA_DIR,
    DB_PATH,
    JOB_TIMEOUT,
    MODEL_REVISION,
    PREVIEW_TTL,
)
from .db import init_db
from .trainer import read_jsonl
from .auth import authenticate, ISSUER, AUDIENCE


@asynccontextmanager
async def lifespan(app):
    import fcntl

    os.umask(0o077)
    init_db()
    lock = (DATA_DIR / "service.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with connection() as c:
        c.execute(
            "UPDATE jobs SET status='interrupted',updated=?,error='service restarted' WHERE status IN ('queued','running')",
            (time.time(),),
        )
    async with mcp.session_manager.run():
        yield
    for proc in list(running.values()):
        if proc.poll() is None:
            import signal

            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    lock.close()


def extra_allowed_hosts(raw: str | None = None) -> list[str]:
    """Parse exact host[:port] entries; wildcard entries are deliberately rejected."""
    value = os.getenv("BERNIX_EXTRA_ALLOWED_HOSTS", "") if raw is None else raw
    hosts = []
    for item in value.split(","):
        host = item.strip()
        if not host:
            continue
        if "*" in host or "/" in host or "@" in host or "\\" in host:
            raise ValueError(f"invalid allowed host entry: {host!r}")
        parsed = urlparse("//" + host)
        if not parsed.hostname or parsed.path or parsed.query or parsed.fragment:
            raise ValueError(f"invalid allowed host entry: {host!r}")
        hosts.append(host)
    return hosts


app = FastAPI(title="Bernix AI", docs_url=None, redoc_url=None, lifespan=lifespan)
mcp = FastMCP(
    "Bernix AI",
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[
            "127.0.0.1:*",
            "localhost:*",
            urlparse(os.getenv("BERNIX_PUBLIC_URL", "http://localhost:8000")).netloc,
            *extra_allowed_hosts(),
        ],
        allowed_origins=[os.getenv("BERNIX_PUBLIC_URL", "http://localhost:8000")],
    ),
)
worker_lock = threading.Lock()
running: dict[str, subprocess.Popen] = {}
download_tokens: dict[str, tuple[str, str, float]] = {}


@contextmanager
def connection():
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    try:
        with c:
            yield c
    finally:
        c.close()


def owner():
    value = _ctx_user.get()
    if not value:
        raise ValueError("authenticated owner is required")
    return value


_ctx_user = ContextVar("owner", default=None)


@mcp.tool(meta={"securitySchemes": [{"type": "oauth2", "scopes": ["bernix:train"]}]})
def ping() -> dict:
    """Check Bernix service and persistent storage readiness."""
    return {
        "ok": True,
        "service": "bernix-ai",
        "storage": str(DATA_DIR),
        "revision": MODEL_REVISION,
        "storage_marker": json.loads((DATA_DIR / "storage-marker.json").read_text())[
            "id"
        ],
    }


@mcp.tool(meta={"securitySchemes": [{"type": "oauth2", "scopes": ["bernix:train"]}]})
def prepare_dataset(jsonl: str, max_steps: int = 5) -> dict:
    """Validate pasted input/output JSONL. Show ALL returned examples, revision, and max_steps to the user and wait for explicit approval before start_training. Files/URLs/PDF IDs are not supported."""
    if not 1 <= max_steps <= 1000:
        raise ValueError("steps must be between 1 and 1000")
    who = owner()
    if len(jsonl.encode()) > 1_000_000:
        raise ValueError("dataset exceeds 1 MB limit")
    rows = read_jsonl_from_text(jsonl)
    if len(rows) > 1000:
        raise ValueError("maximum 1000 examples")
    import shutil

    if shutil.disk_usage(DATA_DIR).free < 1024**3:
        raise ValueError("less than 1 GiB free disk; contact operator")
    rid = uuid.uuid4().hex
    path = DATA_DIR / "datasets" / f"{rid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    (path.with_suffix(".settings.json")).write_text(
        json.dumps({"max_steps": max_steps})
    )
    rev = secrets.token_hex(12)
    with connection() as c:
        c.execute(
            "INSERT INTO previews(id,owner,revision,dataset,created) VALUES(?,?,?,?,?)",
            (rid, who, rev, str(path), time.time()),
        )
    return {
        "max_input_tokens": 128,
        "max_output_tokens": 128,
        "truncation": True,
        "preview_id": rid,
        "revision": rev,
        "max_steps": max_steps,
        "examples": len(rows),
        "preview": rows,
        "expires_in_seconds": PREVIEW_TTL,
    }


def read_jsonl_from_text(text):
    import tempfile

    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".jsonl") as f:
        f.write(text)
        f.flush()
        return read_jsonl(f.name)


def execute_job(jid, dataset):
    with worker_lock:
        with connection() as c:
            row = c.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
            if not row or row["status"] != "queued":
                return
            c.execute(
                "UPDATE jobs SET status='running',updated=? WHERE id=?",
                (time.time(), jid),
            )
        jobdir = ARTIFACT_DIR / jid
        status, error = "failed", None
        try:
            jobdir.mkdir(parents=True, exist_ok=True)
            with connection() as c:
                dataset = c.execute(
                    "SELECT dataset FROM previews WHERE id=?", (row["preview_id"],)
                ).fetchone()[0]
            started = time.monotonic()
            peak_combined_rss = 0
            deadline = started + JOB_TIMEOUT
            prompt = "Bernix unseen reload probe: classify a ticket about resetting a password."
            rows = read_jsonl(dataset)
            while prompt in {r["input"] for r in rows}:
                prompt += " Please."
            commands = [
                [
                    sys.executable,
                    "-m",
                    "bernix.worker",
                    dataset,
                    str(jobdir),
                    str(
                        json.loads(
                            Path(dataset).with_suffix(".settings.json").read_text()
                        )["max_steps"]
                    ),
                ],
                [sys.executable, "-m", "bernix.infer", str(jobdir), prompt],
            ]
            for index, cmd in enumerate(commands):
                with (jobdir / f"process-{index}.log").open("w+") as log:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                        env=os.environ | {"BERNIX_PARENT_PID": str(os.getpid())},
                    )
                    running[jid] = proc
                    while proc.poll() is None:
                        try:
                            peak_combined_rss = max(
                                peak_combined_rss,
                                psutil.Process().memory_info().rss
                                + psutil.Process(proc.pid).memory_info().rss,
                            )
                        except psutil.NoSuchProcess:
                            pass
                        with connection() as c:
                            cancel = c.execute(
                                "SELECT cancel FROM jobs WHERE id=?", (jid,)
                            ).fetchone()[0]
                        if cancel or time.monotonic() >= deadline:
                            import signal

                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                            status = "cancelled" if cancel else "timed_out"
                            raise RuntimeError(status)
                        time.sleep(0.2)
                    if proc.returncode != 0:
                        raise RuntimeError(
                            f"process {index} failed; inspect private server log"
                        )
            manifest_path = jobdir / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            lines = (jobdir / "process-1.log").read_text().splitlines()
            result = json.loads(lines[-1])
            manifest["pipeline_elapsed_seconds"] = time.monotonic() - started
            manifest["api_and_child_peak_rss_sampled_bytes"] = peak_combined_rss
            manifest["reload_verified"] = True
            manifest["unseen_probe"] = result
            manifest_path.write_text(json.dumps(manifest, indent=2))
            status = "succeeded"
        except Exception as exc:
            error = str(exc)
        finally:
            child = running.pop(jid, None)
            if child is not None and child.poll() is None:
                import signal

                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
            with connection() as c:
                cancelled = c.execute(
                    "SELECT cancel FROM jobs WHERE id=?", (jid,)
                ).fetchone()[0]
                if cancelled:
                    status = "cancelled"
                c.execute(
                    "UPDATE jobs SET status=?,updated=?,error=?,artifact=? WHERE id=?",
                    (
                        status,
                        time.time(),
                        error,
                        str(jobdir) if status == "succeeded" else None,
                        jid,
                    ),
                )


@mcp.tool(meta={"securitySchemes": [{"type": "oauth2", "scopes": ["bernix:train"]}]})
def start_training(preview_id: str, revision: str, approved: bool) -> dict:
    """Start CPU training ONLY after the user explicitly approves this exact revision and max_steps. Never infer approval from a request to preview. A repeated call returns the same job."""
    if not approved:
        raise ValueError("Explicit user approval is required")
    who = owner()
    with connection() as c:
        c.execute("BEGIN IMMEDIATE")
        p = c.execute(
            "SELECT * FROM previews WHERE id=? AND owner=?", (preview_id, who)
        ).fetchone()
        if not p:
            raise ValueError("preview not found")
        if time.time() - p["created"] > PREVIEW_TTL:
            raise ValueError("preview expired")
        if p["revision"] != revision:
            raise ValueError("preview revision mismatch")
        if p["state"] == "started":
            previous = c.execute(
                "SELECT id,status FROM jobs WHERE preview_id=? AND owner=?",
                (preview_id, who),
            ).fetchone()
            return {"job_id": previous["id"], "status": previous["status"]}
        active = c.execute(
            "SELECT id FROM jobs WHERE status IN ('queued','running')"
        ).fetchone()
        if active:
            raise ValueError("a training job is already active")
        jid = uuid.uuid4().hex
        c.execute("UPDATE previews SET state='started' WHERE id=?", (preview_id,))
        c.execute(
            "INSERT INTO jobs(id,owner,preview_id,revision,status,created,updated) VALUES(?,?,?,?,?,?,?)",
            (jid, who, preview_id, revision, "queued", time.time(), time.time()),
        )
    threading.Thread(target=_job_thread, args=(jid, p["dataset"]), daemon=True).start()
    return {"job_id": jid, "status": "queued"}


def _job_thread(jid, dataset):
    execute_job(jid, dataset)


@mcp.tool(meta={"securitySchemes": [{"type": "oauth2", "scopes": ["bernix:train"]}]})
def get_job(job_id: str) -> dict:
    """Read status for an owned training job."""
    with connection() as c:
        row = c.execute(
            "SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner())
        ).fetchone()
    if not row:
        raise ValueError("job not found")
    return {k: row[k] for k in ("id", "status", "created", "updated", "error")}


@mcp.tool(meta={"securitySchemes": [{"type": "oauth2", "scopes": ["bernix:train"]}]})
def cancel_job(job_id: str) -> dict:
    """Request cancellation of an owned queued or running job."""
    with connection() as c:
        row = c.execute(
            "SELECT status FROM jobs WHERE id=? AND owner=?", (job_id, owner())
        ).fetchone()
        if not row:
            raise ValueError("job not found")
        if row["status"] not in ("queued", "running"):
            return {"status": row["status"]}
        c.execute(
            "UPDATE jobs SET cancel=1,updated=? WHERE id=?", (time.time(), job_id)
        )
    return {"status": "cancellation_requested"}


@mcp.tool(meta={"securitySchemes": [{"type": "oauth2", "scopes": ["bernix:train"]}]})
def get_artifact(job_id: str) -> dict:
    """Return a short-lived private download link after adapter reload verification."""
    with connection() as c:
        row = c.execute(
            "SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner())
        ).fetchone()
    if not row or row["status"] != "succeeded":
        raise ValueError("artifact unavailable")
    artifact = Path(row["artifact"])
    if not json.loads((artifact / "manifest.json").read_text()).get("reload_verified"):
        raise ValueError("reload not verified")
    if not (artifact / "adapter_model.safetensors").is_file():
        raise ValueError("adapter missing")
    for expired in [
        key for key, value in download_tokens.items() if value[2] < time.time()
    ]:
        download_tokens.pop(expired, None)
    token = secrets.token_urlsafe(32)
    download_tokens[token] = (owner(), job_id, time.time() + ARTIFACT_TTL)
    return {
        "url": os.getenv("BERNIX_PUBLIC_URL", "http://127.0.0.1:8000").rstrip("/")
        + f"/artifacts/{token}",
        "expires_in_seconds": ARTIFACT_TTL,
        "manifest": json.loads((artifact / "manifest.json").read_text()),
    }


app.mount("/mcp", mcp.streamable_http_app())


@app.middleware("http")
async def secure_and_scope(request: Request, call_next):
    if request.url.path.startswith("/mcp") or request.url.path.startswith(
        "/artifacts/"
    ):
        user = await authenticate(request.headers.get("authorization", ""))
        if not user and not request.url.path.startswith("/artifacts/"):
            base = os.getenv("BERNIX_PUBLIC_URL", str(request.base_url).rstrip("/"))
            return JSONResponse(
                {"detail": "Unauthorized"},
                status_code=401,
                headers={
                    "WWW-Authenticate": f'Bearer resource_metadata="{base}/.well-known/oauth-protected-resource"'
                },
            )
        _ctx_user.set(user)
        if request.url.path.startswith("/artifacts/"):
            key = request.url.path.rsplit("/", 1)[-1]
            item = download_tokens.get(key)
            if not item or (user and item[0] != user) or item[2] < time.time():
                return JSONResponse({"detail": "Not found"}, status_code=404)
            directory = ARTIFACT_DIR / item[1]
            import zipfile, io

            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as z:
                for f in directory.iterdir():
                    if f.is_file() and (
                        f.suffix == ".safetensors"
                        or f.name
                        in (
                            "adapter_config.json",
                            "manifest.json",
                            "tokenizer.json",
                            "tokenizer_config.json",
                            "special_tokens_map.json",
                            "spiece.model",
                        )
                    ):
                        z.write(f, f.name)
            from fastapi.responses import Response

            return Response(
                stream.getvalue(),
                media_type="application/zip",
                headers={
                    "Content-Disposition": f"attachment; filename=bernix-{item[1]}.zip",
                    "Cache-Control": "private, no-store",
                    "Referrer-Policy": "no-referrer",
                },
            )
        request.state.bernix_user = user
    return await call_next(request)


@app.get("/.well-known/oauth-protected-resource")
async def oauth_resource():
    return {
        "resource": AUDIENCE,
        "authorization_servers": [ISSUER] if ISSUER else [],
        "scopes_supported": ["bernix:train"],
        "bearer_methods_supported": ["header"],
    }
