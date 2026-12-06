# Hand-over note: stationwatch v0002

**What we ship.** Version **v0002**, a logistic regression that gives the chance a station runs out of bikes in the next hour and warns at 0.5 or above. Start it from the repository root with `MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve`, then open http://127.0.0.1:7860.

**How we chose it.** Only one station-hour in four runs empty, so we chose on average precision, which rewards ranking the stations that will run empty above the rest. Accuracy would not do: the baseline that always says "no" is 75% accurate and finds no empty station. That baseline scores 0.252 on validation. We tried six models: logistic regression with three regularization strengths and random forests with three leaf sizes. Each was repeated on three seeds. The three logistic regressions are effectively tied: their means differ by 0.001, while one model moves by 0.047 between seeds. We took C = 0.1, the highest mean. The best forest scored lower than every logistic regression on each seed, so it is not tied.

**What it scores.** Validation average precision, mean over seeds 42, 1 and 2: **0.763** (range 0.740 to 0.787). On the test rows, scored once after the choice: average precision **0.802**, recall 0.609, precision 0.767. The test score is above every validation seed, so it is probably a lucky split; plan on about 0.76. **What accuracy hides:** the model is 85.5% accurate, yet it **missed 118 of the 302 stations that ran empty (39%)**, and it raised 56 false alarms.

**How to trace and repeat it.** `registry/v0002/metadata.json` records the settings, the training-data fingerprint (`fefa8c4e630e998a`), the library versions and the model file's hash. Every run is logged in `runs/runs.jsonl` with its Git commit. `python -m stationwatch.cli sweep` recreates `reports/` with the same numbers.

**Where it fails and what we did not test.**
- About four in ten empty stations get no warning. Do not drop other checks because of it.
- Lowering the threshold would catch more empty stations for more van trips. We did not tune it, and it should be set from what a missed station and a wasted trip cost you.
- All data is invented. We have not tested it on any real station, and it knows nothing about holidays, road closures or a station's history.
