"""Load the station-hours, split them once and fingerprint the training rows."""

import hashlib

import pandas as pd
from bike_data import FEATURES, TARGET, make_station_hours
from sklearn.model_selection import train_test_split

# The range of each input in the data the model learned from. The app refuses
# values outside it, because the model has nothing to say about them.
LIMITS = {
    "hour": (5, 22),
    "weekday": (0, 6),
    "temp_c": (-20.0, 50.0),
    "rain_mm": (0.0, 5.0),
    "capacity": (15, 35),
    "bikes_now": (0, 35),
    "event_nearby": (0, 1),
    "minutes_since_restock": (0, 719),
}
WHOLE_NUMBERS = {
    "hour",
    "weekday",
    "capacity",
    "bikes_now",
    "event_nearby",
    "minutes_since_restock",
}


def load_data():
    """The 6,000 rows everyone uses: make_station_hours() with its defaults."""
    return make_station_hours()


def split(df, seed):
    """A stratified 60/20/20 split into train, validation and test rows."""
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df[TARGET], random_state=seed
    )
    validation, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=seed
    )
    return {
        name: (part[FEATURES], part[TARGET])
        for name, part in (("train", train), ("validation", validation), ("test", test))
    }


def load_split(seed):
    return split(load_data(), seed)


def fingerprint(x, y):
    """A short SHA-256 of the exact rows, values and their order."""
    frame = pd.concat([x, y], axis=1)
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    )
    return digest.hexdigest()[:16]
