# Model card: stationwatch v0001

## Intended use
Warns the Lakeshore Bike Share operations team, one hour ahead, that a station is
likely to run out of bikes, so a van can be sent early. It returns the chance
that the station runs empty in the next hour; at or above 0.5 it
counts as a warning. First working model, saved before the sweep. It is not the version we ship.

## Model
- Type: logistic regression
- Settings: C=1.0, max_iter=2000, seed=42, threshold=0.5
- Saved: 2026-12-06T12:35:34
- Model file SHA-256: `2d862538d07f80bd2aa5c0f102d8f6b17da93b0207202f9f37dd0096a2b3f7a3`
- Libraries: python 3.12.16, scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.5, joblib 1.6.0

## Data
- Source: `make_station_hours()` from `bike_data.py` with its default arguments
  (6,000 invented station-hours, about one in four labelled "ran empty").
- Split: stratified 60/20/20 into training, validation and test rows, seed
  42.
- Training rows fingerprint: `fefa8c4e630e998a`

## Results
| Measure (val rows) | Most-common-label baseline | This model |
|---|---|---|
| Average precision (chosen on) | 0.252 | 0.762 |
| Recall: share of empty stations warned about | 0.000 | 0.599 |
| Precision: share of warnings that were right | 0.000 | 0.704 |
| F1 | 0.000 | 0.648 |
| Accuracy | 0.748 | 0.836 |
| Empty stations missed | 302 | 121 |
| False alarms | 0 | 76 |

The test rows were **not scored** for this version: only the chosen model is scored on them, once.

**Where it does worst.** On the 1,200 validation rows, at a warning threshold of 0.5, it **missed 121 stations that ran empty** and raised **76 false alarms**. Average precision is used to choose because
only one station-hour in four runs empty: the baseline is about 75% accurate yet
finds no empty station at all.

## Limits
- Trained on 6,000 **invented** station-hours from `bike_data.py`. It has not
  seen a real station, so its numbers say nothing yet about Lakeshore's network.
- It has only seen hours 5 to 22, stations with 15 to 35 docks, temperatures of
  about -17 to 50 C and rain up to 5 mm. The app refuses values outside the
  ranges in `stationwatch.data.LIMITS`.
- It does not know which station it is, where it is, or what happened in the
  hours before; holidays, road closures and broken docks are not in the data.
- It gives a chance, not a plan: a person decides whether to send a van.
