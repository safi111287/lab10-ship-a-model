"""Collect real app evidence using the same local API that powers the UI."""

import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from gradio_client import Client

from stationwatch.serve import EXAMPLE

URL = "http://127.0.0.1:7860"
COMMAND = [sys.executable, "-m", "stationwatch.serve"]


def main():
    env = {**os.environ, "MODEL_ROOT": "registry", "MODEL_VERSION": "v0002"}
    with subprocess.Popen(
        COMMAND,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as app:
        try:
            start = app.stdout.readline().strip()
            if not start.startswith("Stationwatch serving v0002"):
                raise RuntimeError(f"The app did not start: {start}")
            for attempt in range(40):
                if app.poll() is not None:
                    raise RuntimeError(app.stdout.read())
                try:
                    with urlopen(URL, timeout=2) as response:
                        assert response.status == 200
                    client = Client(URL, verbose=False)
                    break
                except (URLError, TimeoutError, ValueError):
                    if attempt == 39:
                        raise
                    time.sleep(0.25)
            probability, result = client.predict(*EXAMPLE, api_name="/predict")
            invalid, error = client.predict(23, *EXAMPLE[1:], api_name="/predict")
            if (
                not 0 <= probability <= 1
                or invalid is not None
                or "between" not in error
            ):
                raise RuntimeError("Unexpected response from the app.")
        finally:
            app.terminate()
    missing = subprocess.run(
        COMMAND,
        env={**env, "MODEL_VERSION": "v9999"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=False,
    )
    message = missing.stderr.strip()
    if missing.returncode == 0 or "Available versions:" not in message:
        raise RuntimeError("No clear startup error for the missing version.")
    evidence = "\n".join(
        [
            "Startup: " + start,
            "Inputs (hour, weekday, temp_c, rain_mm, capacity, bikes_now, "
            "event_nearby, "
            f"minutes_since_restock): {EXAMPLE}",
            f"Prediction: {probability:.6f}; {result}",
            f"Out-of-range input (hour=23): {error}",
            f"Unknown version (MODEL_VERSION=v9999): {message}",
            "",
        ]
    )
    Path("reports/app_check.txt").write_text(evidence, encoding="utf-8")
    print(evidence)


if __name__ == "__main__":
    main()
