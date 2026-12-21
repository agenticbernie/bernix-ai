"""Run the preregistered experiment in a fresh directory, preferably a capped container."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def read_cgroup():
    result = {}
    for name in ("memory.max", "memory.peak", "memory.swap.max", "memory.events", "cpu.max", "cpu.stat"):
        path = Path("/sys/fs/cgroup") / name
        result[name] = path.read_text().strip() if path.exists() else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", PYTHONPATH=str(ROOT))
    started = time.monotonic()
    evidence = {"before": read_cgroup(), "commands": []}

    def run(label, arguments, cwd=ROOT):
        begin = time.monotonic()
        with (output / f"{label}.log").open("x") as log:
            result = subprocess.run([sys.executable, *map(str, arguments)], cwd=cwd,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        evidence["commands"].append({"label": label, "argv": arguments, "cwd": str(cwd),
                                     "returncode": result.returncode,
                                     "elapsed_seconds": time.monotonic() - begin})
        if result.returncode:
            raise RuntimeError(f"{label} failed; see {output / (label + '.log')}")

    def recipe(label, *arguments):
        run(label, ["-m", "bernix.handoff_recipe", *map(str, arguments)])

    try:
        run("unit-tests", ["-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"])
        recipe("validation", "validate", "--tokenizer")
        recipe("smoke-train", "train", "--steps", 2, "--output", output / "smoke")
        recipe("smoke-reload", "compare", "--split", "smoke", "--adapter", output / "smoke/adapter",
               "--output", output / "smoke-compare")
        recipe("initial-train", "train", "--steps", 300, "--output", output / "initial")
        recipe("initial-dev", "compare", "--adapter", output / "initial/adapter", "--output", output / "initial-dev")
        first = json.loads((output / "initial-dev/metrics.json").read_text())
        comparisons = [output / "initial-dev"]
        adapters = [output / "initial/adapter"]
        if first["adapter"]["all_three"] <= first["base"]["all_three"]:
            recipe("alternative-train", "train", "--steps", 300, "--learning-rate", 5e-4,
                   "--output", output / "alternative")
            recipe("alternative-dev", "compare", "--adapter", output / "alternative/adapter",
                   "--output", output / "alternative-dev")
            comparisons.append(output / "alternative-dev")
            adapters.append(output / "alternative/adapter")
        recipe("selection", "select", "--comparisons", *comparisons, "--output", output / "selection.json")
        selection = json.loads((output / "selection.json").read_text())
        selected = next(adapter for adapter, comparison in zip(adapters, comparisons)
                        if json.loads((comparison / "metrics.json").read_text())["adapter_sha256"] == selection["adapter_sha256"])
        recipe("final-test", "compare", "--split", "test", "--adapter", selected,
               "--selection", output / "selection.json", "--output", output / "test")
        # Legacy acceptance writes fixed relative report/data paths; isolate both.
        acceptance = output / "legacy"
        acceptance.mkdir()
        (acceptance / "reports").mkdir()
        (acceptance / "fixtures").symlink_to(ROOT / "fixtures", target_is_directory=True)
        run("legacy-acceptance", [str(ROOT / "tests/run_acceptance.py")], cwd=acceptance)
        run("legacy-recovery", [str(ROOT / "tests/recovery_acceptance.py")], cwd=acceptance)
    finally:
        evidence["after"] = read_cgroup()
        evidence["elapsed_seconds"] = time.monotonic() - started
        (output / "workload.json").write_text(json.dumps(evidence, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
