# stationwatch: will this station run out of bikes?

Model card: [registry/v0002/MODEL_CARD.md](registry/v0002/MODEL_CARD.md)
Run: `MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve`

## What it does

Lakeshore Bike Share wants a warning one hour ahead that a station is about to run out of bikes, so a van can be sent early. stationwatch estimates the chance that a station runs empty in the next hour from eight facts about the station and the hour, and warns when the chance is at least 0.5. The shipped model is **v0002**, a logistic regression. The hand-over note for the operations lead is in [REPORT.md](REPORT.md).

## How to run it

Run every command from the repository root, because `bike_data.py` sits there.

```bash
conda env create -f environment.yml
conda activate lab10-ship-a-model     # also installs the package with pip install -e .

python -m stationwatch.cli sweep      # baseline + 6 runs + 3 seeds; rewrites reports/
python -m stationwatch.cli sweep --save   # the same, and saves the chosen model as a new version

MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve   # http://127.0.0.1:7860

python -m ruff format --check .
python -m ruff check .
python -m pytest
```

In PowerShell, set the variables first: `$env:MODEL_ROOT = "registry"`, `$env:MODEL_VERSION = "v0002"`, then `python -m stationwatch.serve`.

To train one model: `python -m stationwatch.cli train --config configs/forest.yaml --min-samples-leaf 10` (add `--save` to save it as a new version). The sweep takes about 4 seconds on a laptop CPU.

## Configuration

Every setting lives in one frozen `Config` dataclass (`src/stationwatch/config.py`), checked when it is built. Settings are read in this order, weakest first:

1. defaults in the code
2. a YAML file: `configs/base.yaml` (logistic regression) or `configs/forest.yaml` (random forest)
3. `STATIONWATCH_*` environment variables, for example `STATIONWATCH_SEED=7`
4. command-line options, for example `--seed 7`

| Setting | Meaning |
|---|---|
| `seed` | the split, the models and every random choice |
| `model` | `logreg` or `forest` |
| `C`, `max_iter` | logistic regression settings |
| `n_estimators`, `min_samples_leaf` | random forest settings |
| `threshold` | warn when the chance of running empty is at least this |
| `runs_dir`, `registry_dir`, `reports_dir` | where runs, versions and reports go |

A misspelled or invalid setting stops the run with a clear message, for example `Settings error: unknown setting(s) ['treshold'] in the environment ...` or `Settings error: C must be greater than 0`. The sweep plan (the six runs and the seeds) is in `configs/sweep.yaml`.

**.env.** Copy `.env.example` to `.env` to set `STATIONWATCH_*`, `MODEL_ROOT` and `MODEL_VERSION` without typing them each time. The commands read it, real environment variables win over it, and `.env` is ignored by Git. There are no secrets in this project.

## Data and split

`bike_data.py` (given, unchanged, the first commit) creates 6,000 invented station-hours with `make_station_hours()` and its default arguments. There are no missing values. The label `runs_empty` is 1 for **1,509 rows (25.2%)**.

The split is made once, before anything is fitted: a stratified 60/20/20 split into 3,600 training, 1,200 validation and 1,200 test rows, with the seed from the Config (42). Each part keeps the 25% share of empty stations. Every run stores a fingerprint (SHA-256) of its training rows; for seed 42 it is `fefa8c4e630e998a`. The test rows are used once, for the chosen model only.

## Experiments

**What we choose on.** Average precision on the validation rows. Only one station-hour in four runs empty, so a model that always says "no" is 75% accurate and finds no empty station at all. Average precision measures how well the model ranks stations that will run empty above those that will not, without fixing a threshold first. We also report recall, precision, missed stations and false alarms at the 0.5 threshold.

**What we tried** (`reports/results.csv`, every run also in `runs/runs.jsonl` with its settings, data fingerprint and Git commit):

- the most-common-label baseline, on the same validation rows
- logistic regression (scaled inputs) with C = 0.01, 0.1 and 1.0
- random forest with 200 trees and min_samples_leaf = 1, 5 and 20

Then every candidate was repeated on seeds 42, 1 and 2 (a new split and a new model each). Validation average precision, mean over the three seeds, with the range:

| Candidate | Mean | Range |
|---|---|---|
| Most common label (baseline, seed 42) | 0.252 | |
| **Logistic regression, C = 0.1** | **0.763** | 0.740 to 0.787 |
| Logistic regression, C = 1.0 | 0.762 | 0.739 to 0.786 |
| Logistic regression, C = 0.01 | 0.762 | 0.738 to 0.786 |
| Random forest, leaf 5 | 0.740 | 0.727 to 0.753 |
| Random forest, leaf 20 | 0.731 | 0.711 to 0.750 |
| Random forest, leaf 1 | 0.722 | 0.715 to 0.733 |

**How we chose.** The three logistic regressions are effectively tied: they differ by 0.001, while one model moves by 0.047 between seeds. We took C = 0.1, the highest mean, but C = 0.01 or 1.0 would do as well. The forests are not tied with them: the seed ranges overlap, but on each seed, scored on the same validation rows, the best forest is below every logistic regression (by 0.011 to 0.034). The chosen settings were then scored once on the test rows (`reports/final.json`): average precision **0.802**, recall 0.609, precision 0.767, accuracy 0.855.

Running the same settings twice gives identical metrics and the same fingerprint (tested), and rerunning the sweep recreates `reports/final.json` exactly. The run IDs in `results.csv` are new on each run.

## Versions

Each version in `registry/` holds `model.joblib`, a `metadata.json` (settings, metrics, baseline, data fingerprint, library versions and the SHA-256 of the model file) and a `MODEL_CARD.md` written by code from that metadata. A save always makes a new folder and never overwrites one.

| Version | What it is |
|---|---|
| v0001 | The first working model: logistic regression C = 1.0, saved before the sweep. Validation scores only. Not shipped. |
| **v0002** | **The chosen model**: logistic regression C = 0.1, from `cli sweep --save`, with its test scores. **This is the version we ship.** |

**Pickle warning.** `model.joblib` files are pickles, and loading a pickle can run any code inside it. `load_version` refuses a model file whose hash does not match its metadata, but that only proves the file has not changed since it was saved; it does not make a file from someone else safe. Only load versions this code saved itself, and never load a model file someone sends you.

## Running the app

The app reads two environment variables, as a deployed service would:

- `MODEL_ROOT`: the folder of versions (default `registry`)
- `MODEL_VERSION`: the version to serve, for example `v0002` (default `latest`)

We ship **v0002**: always set `MODEL_VERSION=v0002`. If you save a new version and leave the default `latest`, the app silently serves the new one; if you set an old version, it keeps serving that one.

The app takes the eight inputs and returns the chance of running empty in the next hour and the decision. A missing value, a value that is not a number, a value outside the range the model was trained on (for example hour 25) or more bikes than docks gets a clear message, not an error trace. Starting with a version that does not exist stops with a message that names the available versions. The evidence is in `reports/app_check.txt`.

## Tests

`python -m pytest` runs 21 test functions (37 cases, about 1 second), several of them parametrized:

- config precedence: default, then file, then environment, then command line (parametrized)
- invalid values, a misspelled setting in a file or the environment, and a bad environment value stop with a clear message
- the split sizes, no overlap, and the 25% share kept in each part
- the same seed gives the same fingerprint, a different seed a different one, and the same config identical metrics
- both kinds of model beat the most-common-label baseline (parametrized)
- the run log records runs and finds the best one
- two saves give two versions without overwriting, and versions load by name and as latest
- a changed model file is refused: the test replaces it with another valid model, so only the hash check can catch it
- a missing version names the available ones
- the model card has the five headings, shows the baseline and says whether the test rows were scored
- the app gives a chance between 0 and 1 for good input and a clear message for missing or bad input (parametrized), and for a missing version at start

## Limitations

- **Invented data.** All 6,000 rows come from `bike_data.py`. Nothing here shows how the model does on real stations.
- **It misses many empty stations.** At the 0.5 threshold it missed 118 of the 302 test stations that ran empty (39%) and raised 56 false alarms. A lower threshold would catch more at the cost of more van trips; we did not tune it.
- **One test split.** The test score (0.802) is above every validation seed (0.740 to 0.787), so it is likely a lucky split. Expect about 0.76.
- **What it has not seen.** Hours outside 5 to 22, other station sizes, the station's location or history, holidays and road closures.
- **A suggestion, not a decision.** A person decides whether to send a van.
