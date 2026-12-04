"""Write a run record immediately and query runs by validation score."""

import json
import subprocess
from pathlib import Path


def code_version():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class RunLog:
    def __init__(self, directory):
        self.path = Path(directory) / "runs.jsonl"

    def record(self, run):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(run, sort_keys=True, allow_nan=False) + "\n")

    def read(self, batch=None):
        if not self.path.exists():
            return []
        runs = [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
        ]
        return [run for run in runs if batch is None or run["batch"] == batch]

    def best(self, batch=None):
        candidates = [run for run in self.read(batch) if run["stage"] == "candidate"]
        return max(
            candidates,
            key=lambda run: run["validation"]["average_precision"],
            default=None,
        )
