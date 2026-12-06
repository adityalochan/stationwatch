"""Training repeats exactly and beats the most-common-label baseline."""

import pytest

from stationwatch.config import load_config
from stationwatch.train import baseline, train


def test_same_config_gives_identical_metrics_and_fingerprint():
    cfg = load_config(overrides={"model": "forest", "n_estimators": 30}, environ={})
    _, first, first_id = train(cfg)
    _, again, again_id = train(cfg)
    assert first == again
    assert first_id == again_id


@pytest.mark.parametrize("model", ["logreg", "forest"])
def test_model_beats_the_most_common_label_baseline(model):
    cfg = load_config(overrides={"model": model, "n_estimators": 50}, environ={})
    _, metrics, _ = train(cfg)
    _, base = baseline(cfg)
    assert base["val_recall"] == 0.0  # the baseline never warns
    assert metrics["val_average_precision"] > base["val_average_precision"] + 0.3
