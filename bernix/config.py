import os
from pathlib import Path

MODEL_ID = "google/flan-t5-small"
# Immutable Hugging Face revision pinned for reproducible base weights.
MODEL_REVISION = os.getenv(
    "BERNIX_MODEL_REVISION", "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
).strip()
DATA_DIR = Path(os.getenv("BERNIX_DATA_DIR", "./var")).expanduser().resolve()
DB_PATH = DATA_DIR / "bernix.sqlite3"
ARTIFACT_DIR = DATA_DIR / "artifacts"
PREVIEW_TTL = 3600
JOB_TIMEOUT = int(os.getenv("BERNIX_JOB_TIMEOUT", "21600"))
ARTIFACT_TTL = int(os.getenv("BERNIX_ARTIFACT_TTL", "900"))

import re

if not re.fullmatch(r"[0-9a-f]{40}", MODEL_REVISION):
    raise ValueError("Model revision must be an immutable commit hash")
