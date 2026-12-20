"""Read-only deployment resource report; does not purchase or provision anything."""

import json
import shutil
from pathlib import Path
from .config import DATA_DIR


def read(path):
    p = Path(path)
    return p.read_text().strip() if p.exists() else None


if __name__ == "__main__":
    usage = shutil.disk_usage(DATA_DIR)
    print(
        json.dumps(
            {
                "data_dir": str(DATA_DIR),
                "storage_marker": read(DATA_DIR / "storage-marker.json"),
                "disk_total_bytes": usage.total,
                "disk_free_bytes": usage.free,
                "memory_max": read("/sys/fs/cgroup/memory.max")
                or read("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
                "memory_peak": read("/sys/fs/cgroup/memory.peak")
                or read("/sys/fs/cgroup/memory/memory.max_usage_in_bytes"),
                "cpu_max": read("/sys/fs/cgroup/cpu.max"),
                "cpu_quota_us": read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
                "cpu_period_us": read("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
                "persistence_across_redeploy": "must compare storage marker after actual redeploy",
            },
            indent=2,
        )
    )
