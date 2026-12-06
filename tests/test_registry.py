"""Versions are never overwritten, load by name or as latest, and a changed
model file is refused."""

import joblib
import pytest
from sklearn.dummy import DummyClassifier

from stationwatch.config import Config
from stationwatch.registry import (
    MODEL_FILE,
    IntegrityError,
    VersionNotFound,
    load_version,
    save_version,
    sha256_file,
)


def _model(strategy):
    return DummyClassifier(strategy=strategy).fit([[0], [1], [1]], [0, 1, 1])


def test_two_saves_give_two_versions_and_never_overwrite(tmp_path):
    first = save_version(_model("most_frequent"), Config(), {"a": 1}, "id1", tmp_path)
    first_hash = sha256_file(first / MODEL_FILE)
    second = save_version(_model("prior"), Config(seed=1), {"a": 2}, "id2", tmp_path)

    assert (first.name, second.name) == ("v0001", "v0002")
    assert sha256_file(first / MODEL_FILE) == first_hash
    _, meta = load_version(tmp_path, "v0001")
    assert meta["data_id"] == "id1"
    _, latest = load_version(tmp_path, "latest")
    assert latest["version"] == "v0002" and latest["config"]["seed"] == 1


def test_a_changed_model_file_is_refused(tmp_path):
    folder = save_version(_model("most_frequent"), Config(), {}, "id", tmp_path)
    # A different model that joblib would load without complaint: only the hash
    # check can catch it.
    joblib.dump(_model("prior"), folder / MODEL_FILE)
    with pytest.raises(IntegrityError, match="does not match the hash"):
        load_version(tmp_path, "v0001")


def test_a_missing_version_names_the_available_ones(tmp_path):
    save_version(_model("most_frequent"), Config(), {}, "id", tmp_path)
    with pytest.raises(VersionNotFound, match="v9999 not found.*available.*v0001"):
        load_version(tmp_path, "v9999")
