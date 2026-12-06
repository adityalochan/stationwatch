"""The split is made once, has the right sizes and the parts do not overlap."""

from bike_data import TARGET

from stationwatch.data import fingerprint, load_data, load_split


def test_split_sizes_and_no_overlap():
    parts = load_split(seed=42)
    sizes = {name: len(x) for name, (x, _) in parts.items()}
    assert sizes == {"train": 3600, "validation": 1200, "test": 1200}
    rows = [set(x.index) for x, _ in parts.values()]
    assert not (rows[0] & rows[1] or rows[0] & rows[2] or rows[1] & rows[2])
    assert len(rows[0] | rows[1] | rows[2]) == len(load_data())


def test_split_keeps_the_share_of_empty_stations():
    overall = load_data()[TARGET].mean()
    for _, y in load_split(seed=42).values():
        assert abs(y.mean() - overall) < 0.01


def test_same_seed_same_fingerprint_different_seed_different():
    first = fingerprint(*load_split(seed=42)["train"])
    again = fingerprint(*load_split(seed=42)["train"])
    other = fingerprint(*load_split(seed=7)["train"])
    assert first == again
    assert first != other
