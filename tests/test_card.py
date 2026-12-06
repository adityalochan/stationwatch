"""The model card has the required headings and shows the baseline."""

from sklearn.dummy import DummyClassifier

from stationwatch.card import write_card
from stationwatch.config import Config
from stationwatch.registry import save_version

HEADINGS = ["## Intended use", "## Model", "## Data", "## Results", "## Limits"]
VAL = {
    "val_average_precision": 0.762,
    "val_recall": 0.6,
    "val_missed_empty": 121,
    "val_false_alarms": 76,
}
BASE = {"val_average_precision": 0.252, "val_recall": 0.0, "val_missed_empty": 302}


def _save(tmp_path, metrics):
    model = DummyClassifier().fit([[0], [1]], [0, 1])
    return save_version(model, Config(), metrics, "abc123", tmp_path, baseline=BASE)


def test_card_has_the_headings_and_the_baseline(tmp_path):
    _save(tmp_path, VAL)
    text = write_card(tmp_path, "v0001").read_text(encoding="utf-8")
    for heading in HEADINGS:
        assert heading in text
    assert "Most-common-label baseline" in text
    assert "0.252" in text and "0.762" in text
    assert "missed 121 stations" in text
    assert "not scored" in text  # no test score for a version that was not chosen


def test_card_of_the_chosen_model_says_test_rows_were_scored_once(tmp_path):
    test = {"test_average_precision": 0.75, "test_missed_empty": 118}
    test |= {"test_false_alarms": 70}
    _save(tmp_path, VAL | test)
    text = write_card(tmp_path).read_text(encoding="utf-8")
    assert "scored **once**" in text
    assert "missed 118 stations" in text and "70 false alarms" in text
