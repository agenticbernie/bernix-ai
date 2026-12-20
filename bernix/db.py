import sqlite3
import os
import json
import uuid
from .config import DB_PATH, DATA_DIR


def init_db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    probe = DATA_DIR / ".write-check"
    os.chmod(DATA_DIR, 0o700)
    with probe.open("w") as f:
        f.write("ok")
        f.flush()
        os.fsync(f.fileno())
    marker = DATA_DIR / "storage-marker.json"
    if not marker.exists():
        marker.write_text(json.dumps({"id": uuid.uuid4().hex}))
    probe.unlink()
    with sqlite3.connect(DB_PATH) as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute(
            "CREATE TABLE IF NOT EXISTS previews(id TEXT PRIMARY KEY, owner TEXT, revision TEXT, dataset TEXT, created REAL, state TEXT DEFAULT 'pending')"
        )
        c.execute(
            "CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, owner TEXT, preview_id TEXT, revision TEXT, status TEXT, created REAL, updated REAL, error TEXT, artifact TEXT, cancel INTEGER DEFAULT 0)"
        )

        c.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS one_active_job ON jobs((1)) WHERE status IN ('queued','running')"
        )
        c.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS one_job_per_preview ON jobs(preview_id)"
        )
