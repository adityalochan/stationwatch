"""The Gradio app: the chance that a station runs out of bikes in the next hour.

Settings come from the environment, as for a deployed service:
    MODEL_ROOT     folder of saved versions (default: registry)
    MODEL_VERSION  version to serve, for example v0002 (default: latest)
    HOST, PORT     where to listen (default: 127.0.0.1 and 7860)

Run from the repository root:  python -m stationwatch.serve
"""

import math
import os
import sys

import pandas as pd
from bike_data import FEATURES

from .config import load_dotenv
from .data import LIMITS, WHOLE_NUMBERS
from .registry import IntegrityError, VersionNotFound, load_version

_cache = {}


def model_settings():
    return (
        os.environ.get("MODEL_ROOT", "registry"),
        os.environ.get("MODEL_VERSION", "latest"),
    )


def get_model():
    """Load the version named by the environment once, after its hash check."""
    key = model_settings()
    if key not in _cache:
        _cache[key] = load_version(*key)
    return _cache[key]


def check_inputs(values):
    """Return the eight inputs as numbers, or raise ValueError with a message a
    person can act on."""
    row = {}
    for name in FEATURES:
        value = values.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"{name} is required.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number, got {value!r}.") from None
        if math.isnan(number):
            raise ValueError(f"{name} is required.")
        low, high = LIMITS[name]
        if not low <= number <= high:
            raise ValueError(f"{name} must be between {low} and {high}, got {value}.")
        if name in WHOLE_NUMBERS and not number.is_integer():
            raise ValueError(f"{name} must be a whole number, got {value}.")
        row[name] = number
    if row["bikes_now"] > row["capacity"]:
        raise ValueError(
            f"bikes_now ({row['bikes_now']:g}) cannot be more than "
            f"capacity ({row['capacity']:g})."
        )
    return row


def predict(values):
    """The chance of running empty in the next hour, and whether to warn."""
    row = check_inputs(values)
    model, meta = get_model()
    frame = pd.DataFrame([row], columns=FEATURES)
    chance = float(model.predict_proba(frame)[0, 1])
    threshold = meta["config"]["threshold"]
    return {
        "chance": chance,
        "warning": chance >= threshold,
        "threshold": threshold,
        "version": meta["version"],
    }


def build_app():
    import gradio as gr

    _, meta = get_model()

    def answer(*inputs):
        try:
            result = predict(dict(zip(FEATURES, inputs, strict=True)))
        except ValueError as err:
            raise gr.Error(str(err)) from None
        decision = (
            f"WARNING: likely to run empty (at or above {result['threshold']})"
            if result["warning"]
            else f"No warning (below {result['threshold']})"
        )
        return round(result["chance"], 3), decision

    labels = {
        "hour": "Hour of the day (5 to 22)",
        "weekday": "Day of the week (0 = Monday to 6 = Sunday)",
        "temp_c": "Temperature (C)",
        "rain_mm": "Rain this hour (mm)",
        "capacity": "Docks at the station",
        "bikes_now": "Bikes at the station now",
        "event_nearby": "Event nearby (1 = yes, 0 = no)",
        "minutes_since_restock": "Minutes since the last restock",
    }
    example = [17, 2, 18.0, 0.0, 19, 3, 0, 240]
    return gr.Interface(
        fn=answer,
        inputs=[gr.Number(label=labels[name]) for name in FEATURES],
        outputs=[
            gr.Number(label="Chance of running empty in the next hour"),
            gr.Textbox(label="Decision"),
        ],
        examples=[example],
        title=f"stationwatch {meta['version']}: will this station run out of bikes?",
        flagging_mode="never",
    )


def main():
    load_dotenv()
    root, version = model_settings()
    try:
        _, meta = get_model()
    except (VersionNotFound, IntegrityError) as err:
        sys.exit(f"stationwatch cannot start: {err}")
    print(
        f"stationwatch: serving model {meta['version']} from {root}/ "
        f"(MODEL_VERSION={version}, warning threshold {meta['config']['threshold']})"
    )
    build_app().launch(
        server_name=os.environ.get("HOST", "127.0.0.1"),
        server_port=int(os.environ.get("PORT", "7860")),
    )


if __name__ == "__main__":
    main()
