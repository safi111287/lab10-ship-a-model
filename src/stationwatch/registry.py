"""Save immutable local versions and check integrity before deserializing."""

import hashlib
import json
import re
import shutil
from pathlib import Path

import joblib

from .card import render_card

VERSION_PATTERN = re.compile(r"v[0-9]{4,}")
MODEL_NAME = "model.joblib"


def versions(root):
    directory = Path(root)
    if not directory.is_dir():
        return []
    names = [
        child.name
        for child in directory.iterdir()
        if child.is_dir()
        and VERSION_PATTERN.fullmatch(child.name)
        and (child / "metadata.json").is_file()
    ]
    return sorted(names, key=lambda name: int(name[1:]))


def save_version(root, model, metadata):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    occupied = [
        int(path.name[1:])
        for path in root.iterdir()
        if VERSION_PATTERN.fullmatch(path.name)
    ]
    number = max(occupied, default=0) + 1
    while True:
        version = f"v{number:04d}"
        path = root / version
        try:
            path.mkdir()
            break
        except FileExistsError:
            number += 1
    try:
        model_path = path / MODEL_NAME
        joblib.dump(model, model_path, compress=3)
        with model_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        saved = {
            **metadata,
            "version": version,
            "model_sha256": digest,
        }
        (path / "MODEL_CARD.md").write_text(render_card(saved), encoding="utf-8")
        (path / "metadata.json").write_text(
            json.dumps(saved, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(path)
        raise
    return version


def load_version(root, name):
    available = versions(root)
    version = available[-1] if name == "latest" and available else name
    if version not in available:
        choices = ", ".join(available) or "none"
        raise ValueError(
            f"Model version {name!r} not found. Available versions: {choices}."
        )
    path = Path(root) / version
    try:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        with (path / MODEL_NAME).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != metadata["model_sha256"]:
                raise ValueError(
                    f"Model file for {version} failed the SHA-256 integrity check."
                )
            stream.seek(0)
            return joblib.load(stream), metadata
    except (OSError, KeyError) as exc:
        raise ValueError(
            f"Model files for {version} are missing or incomplete."
        ) from exc
