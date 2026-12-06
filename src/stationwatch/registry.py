"""Versioned model storage: registry/v0001/, v0002/, and so on.

joblib files are pickles, and loading one can run code. Only load versions that
this code saved itself; never load a model file someone else sends you.
"""

import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

MODEL_FILE = "model.joblib"
META_FILE = "metadata.json"


class IntegrityError(RuntimeError):
    """The model file does not match the hash recorded when it was saved."""


class VersionNotFound(FileNotFoundError):
    """The requested version is not in the registry."""


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_versions(root):
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and p.name[1:].isdigit())


def next_version(root):
    versions = list_versions(root)
    return f"v{int(versions[-1][1:]) + 1:04d}" if versions else "v0001"


def save_version(model, cfg, metrics, data_id, root, baseline=None, note=""):
    """Write a new version folder and return its path. Never overwrites."""
    root = Path(root)
    folder = root / next_version(root)
    folder.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, folder / MODEL_FILE)
    meta = {
        "version": folder.name,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": note,
        "config": cfg.as_dict(),
        "metrics": metrics,
        "baseline": baseline or {},
        "data_id": data_id,
        "model_sha256": sha256_file(folder / MODEL_FILE),
        "libraries": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
    }
    (folder / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def resolve(root, version="latest"):
    """The folder of a version by name, or the newest for "latest"."""
    root = Path(root)
    versions = list_versions(root)
    if not versions:
        raise VersionNotFound(f"no model versions in {root}/")
    name = versions[-1] if version == "latest" else version
    if name not in versions:
        raise VersionNotFound(
            f"model version {name} not found in {root}/; "
            f"available versions: {', '.join(versions)}"
        )
    return root / name


def read_metadata(folder):
    return json.loads((Path(folder) / META_FILE).read_text(encoding="utf-8"))


def load_version(root, version="latest"):
    """Load a model after checking its hash. Returns the model and its metadata."""
    folder = resolve(root, version)
    meta = read_metadata(folder)
    if sha256_file(folder / MODEL_FILE) != meta["model_sha256"]:
        raise IntegrityError(
            f"{folder / MODEL_FILE} does not match the hash saved with it; "
            "refusing to load it"
        )
    return joblib.load(folder / MODEL_FILE), meta
