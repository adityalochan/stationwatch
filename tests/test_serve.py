"""The app gives a chance for good input and a clear message for bad input."""

import pytest
from bike_data import FEATURES

from stationwatch import serve

GOOD = dict(zip(FEATURES, [17, 2, 18.0, 0.0, 19, 3, 0, 240], strict=True))


@pytest.fixture(autouse=True)
def shipped_version(monkeypatch):
    monkeypatch.setenv("MODEL_ROOT", "registry")
    monkeypatch.setenv("MODEL_VERSION", "v0002")


def test_good_input_gives_a_chance_between_0_and_1():
    result = serve.predict(GOOD)
    assert 0.0 <= result["chance"] <= 1.0
    assert result["version"] == "v0002"
    assert result["warning"] == (result["chance"] >= result["threshold"])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("hour", None, "hour is required"),
        ("temp_c", "", "temp_c is required"),
        ("hour", 23, "hour must be between 5 and 22"),
        ("weekday", -1, "weekday must be between 0 and 6"),
        ("rain_mm", 12.0, "rain_mm must be between"),
        ("event_nearby", 2, "event_nearby must be between 0 and 1"),
        ("capacity", 19.5, "capacity must be a whole number"),
        ("bikes_now", 25, r"bikes_now \(25\) cannot be more than capacity"),
        ("minutes_since_restock", "soon", "must be a number"),
    ],
)
def test_bad_input_gets_a_clear_message(field, value, message):
    with pytest.raises(ValueError, match=message):
        serve.predict(GOOD | {field: value})


def test_a_missing_version_gives_a_clear_message_at_start(monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "v9999")
    with pytest.raises(SystemExit, match="v9999 not found.*v0001, v0002"):
        serve.main()
