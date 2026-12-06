"""Write a model card from the metadata saved with a model version."""

from pathlib import Path

from .registry import read_metadata, resolve

MEASURES = [
    ("average_precision", "Average precision (chosen on)"),
    ("recall", "Recall: share of empty stations warned about"),
    ("precision", "Precision: share of warnings that were right"),
    ("f1", "F1"),
    ("accuracy", "Accuracy"),
    ("missed_empty", "Empty stations missed"),
    ("false_alarms", "False alarms"),
]

LIMITS = """\
- Trained on 6,000 **invented** station-hours from `bike_data.py`. It has not
  seen a real station, so its numbers say nothing yet about Lakeshore's network.
- It has only seen hours 5 to 22, stations with 15 to 35 docks, temperatures of
  about -17 to 50 C and rain up to 5 mm. The app refuses values outside the
  ranges in `stationwatch.data.LIMITS`.
- It does not know which station it is, where it is, or what happened in the
  hours before; holidays, road closures and broken docks are not in the data.
- It gives a chance, not a plan: a person decides whether to send a van."""


def _value(metrics, key):
    if key not in metrics:
        return "not scored"
    value = metrics[key]
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def _table(meta, split):
    model, base = meta["metrics"], meta["baseline"]
    rows = [
        f"| Measure ({split} rows) | Most-common-label baseline | This model |",
        "|---|---|---|",
    ]
    for key, label in MEASURES:
        name = f"{split}_{key}"
        rows.append(f"| {label} | {_value(base, name)} | {_value(model, name)} |")
    return "\n".join(rows)


def _settings(cfg):
    keys = (
        ("C", "max_iter")
        if cfg["model"] == "logreg"
        else (
            "n_estimators",
            "min_samples_leaf",
        )
    )
    return ", ".join(f"{k}={cfg[k]}" for k in (*keys, "seed", "threshold"))


def card_text(meta):
    cfg, metrics = meta["config"], meta["metrics"]
    kind = {"logreg": "logistic regression", "forest": "random forest"}[cfg["model"]]
    tested = "test_average_precision" in metrics
    if tested:
        results = (
            f"{_table(meta, 'val')}\n\n{_table(meta, 'test')}\n\n"
            "The test rows were scored **once**, for this chosen model, after it was "
            "chosen on the validation rows."
        )
        worst = (
            f"On the 1,200 test rows, at a warning threshold of {cfg['threshold']}, "
            f"it **missed {metrics['test_missed_empty']} stations that ran empty** "
            f"and raised **{metrics['test_false_alarms']} false alarms**."
        )
    else:
        results = (
            f"{_table(meta, 'val')}\n\n"
            "The test rows were **not scored** for this version: only the chosen "
            "model is scored on them, once."
        )
        worst = (
            f"On the 1,200 validation rows, at a warning threshold of "
            f"{cfg['threshold']}, it **missed {metrics['val_missed_empty']} stations "
            f"that ran empty** and raised **{metrics['val_false_alarms']} false "
            "alarms**."
        )
    libs = ", ".join(f"{k} {v}" for k, v in meta["libraries"].items())
    return f"""# Model card: stationwatch {meta["version"]}

## Intended use
Warns the Lakeshore Bike Share operations team, one hour ahead, that a station is
likely to run out of bikes, so a van can be sent early. It returns the chance
that the station runs empty in the next hour; at or above {cfg["threshold"]} it
counts as a warning. {meta["note"]}

## Model
- Type: {kind}
- Settings: {_settings(cfg)}
- Saved: {meta["created"]}
- Model file SHA-256: `{meta["model_sha256"]}`
- Libraries: {libs}

## Data
- Source: `make_station_hours()` from `bike_data.py` with its default arguments
  (6,000 invented station-hours, about one in four labelled "ran empty").
- Split: stratified 60/20/20 into training, validation and test rows, seed
  {cfg["seed"]}.
- Training rows fingerprint: `{meta["data_id"]}`

## Results
{results}

**Where it does worst.** {worst} Average precision is used to choose because
only one station-hour in four runs empty: the baseline is about 75% accurate yet
finds no empty station at all.

## Limits
{LIMITS}
"""


def write_card(root, version="latest"):
    folder = resolve(root, version)
    path = Path(folder) / "MODEL_CARD.md"
    path.write_text(card_text(read_metadata(folder)), encoding="utf-8")
    return path
