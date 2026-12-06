"""Command line: train one model, or run the whole sweep.

python -m stationwatch.cli train --config configs/base.yaml --save
python -m stationwatch.cli sweep --save
"""

import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path

import yaml

from .card import write_card
from .config import ConfigError, load_config, load_dotenv
from .data import fingerprint, load_split
from .registry import save_version
from .tracking import RunLog
from .train import baseline, score_test, train

SIMPLEST_FIRST = {"logreg": 0, "forest": 1}


def describe(cfg):
    if cfg.model == "logreg":
        return f"logreg C={cfg.C}"
    return f"forest trees={cfg.n_estimators} leaf={cfg.min_samples_leaf}"


def rounded(metrics):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}


def run_one(cfg, log, stage):
    """Train, record the run as it happens, and return a row for the results."""
    model, metrics, data_id = train(cfg)
    run_id = log.record(cfg.as_dict(), metrics, data_id, note=stage)
    row = {"run_id": run_id, "stage": stage, "candidate": describe(cfg)}
    row |= {"seed": cfg.seed, "data_id": data_id} | rounded(metrics)
    print(
        f"{run_id}  {stage:<8} {row['candidate']:<28} seed {cfg.seed:<3} "
        f"val AP {metrics['val_average_precision']:.3f}"
    )
    return model, row


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def choose(summary):
    """The best mean average precision wins, unless a simpler model is effectively
    tied with it: its mean falls inside the best one's seed range."""
    best = max(summary, key=lambda c: c["mean"])
    for c in summary:
        c["tied_with_best"] = c is best or c["mean"] >= best["min"]
    tied = [c for c in summary if c["tied_with_best"]]
    chosen = min(tied, key=lambda c: (SIMPLEST_FIRST[c["model"]], -c["mean"]))
    reason = "highest mean validation average precision over the seeds"
    if chosen is not best:
        reason = (
            f"effectively tied with {best['candidate']} (its mean is inside that "
            "model's seed range), and simpler, so it was preferred"
        )
    return chosen, reason


def sweep(args, environ):
    plan = yaml.safe_load(Path(args.plan).read_text(encoding="utf-8"))
    configs = [
        load_config(item.pop("config"), item, environ=environ)
        for item in (dict(run) for run in plan["runs"])
    ]
    first = configs[0]
    log = RunLog(first.runs_dir)
    reports = Path(first.reports_dir)

    _, base_val = baseline(first)
    data_id = fingerprint(*load_split(first.seed)["train"])
    base_id = log.record(first.as_dict(), base_val, data_id, note="baseline")
    rows = [
        {
            "run_id": base_id,
            "stage": "baseline",
            "candidate": "most common label",
            "seed": first.seed,
            "data_id": data_id,
        }
        | rounded(base_val)
    ]
    print(f"baseline val AP {base_val['val_average_precision']:.3f}")

    swept = [(cfg, run_one(cfg, log, "sweep")[1]) for cfg in configs]
    rows += [row for _, row in swept]
    ranked = sorted(swept, key=lambda p: -p[1]["val_average_precision"])

    summary = []
    for cfg, _ in ranked:
        scores = []
        for seed in plan["seeds"]:
            _, row = run_one(
                load_config(overrides=cfg.as_dict() | {"seed": seed}, environ={}),
                log,
                "seeds",
            )
            rows.append(row)
            scores.append(row["val_average_precision"])
        summary.append(
            {
                "candidate": describe(cfg),
                "model": cfg.model,
                "config": cfg,
                "mean": statistics.mean(scores),
                "min": min(scores),
                "max": max(scores),
            }
        )
    write_csv(reports / "results.csv", rows)

    chosen, reason = choose(summary)
    cfg = chosen["config"]
    model, val, data_id = train(cfg)
    test = score_test(model, cfg)  # the only time the test rows are used
    base_model, base_val = baseline(cfg)
    base_test = score_test(base_model, cfg)
    final = {
        "chosen": chosen["candidate"],
        "reason": reason,
        "chosen_on": "validation average precision, mean over seeds "
        + ", ".join(map(str, plan["seeds"])),
        "settings": cfg.as_dict(),
        "data_id": data_id,
        "seed_summary": [
            {
                k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in c.items()
                if k != "config"
            }
            for c in summary
        ],
        "validation": val,
        "test": test,
        "baseline": base_val | base_test,
    }
    (reports / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"chosen: {chosen['candidate']} ({reason})")
    print(f"test AP {test['test_average_precision']:.3f}; wrote {reports}/")

    if args.save:
        note = f"Chosen by the sweep: {reason}."
        folder = save_version(
            model,
            cfg,
            val | test,
            data_id,
            cfg.registry_dir,
            baseline=base_val | base_test,
            note=note,
        )
        print(f"saved {folder}; card at {write_card(cfg.registry_dir, folder.name)}")


def train_one(args, environ):
    overrides = {
        k: getattr(args, k)
        for k in ("model", "C", "n_estimators", "min_samples_leaf", "seed", "threshold")
    }
    cfg = load_config(args.config, overrides, environ=environ)
    model, row = run_one(cfg, RunLog(cfg.runs_dir), "train")
    if args.save:
        _, base_val = baseline(cfg)
        metrics = {k: v for k, v in row.items() if k.startswith("val_")}
        folder = save_version(
            model,
            cfg,
            metrics,
            row["data_id"],
            cfg.registry_dir,
            baseline=base_val,
            note=args.note,
        )
        print(f"saved {folder}; card at {write_card(cfg.registry_dir, folder.name)}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], allow_abbrev=False
    )
    sub = ap.add_subparsers(dest="command", required=True)

    one = sub.add_parser(
        "train", help="train one model from a config file", allow_abbrev=False
    )
    one.add_argument("--config", help="path to a YAML settings file")
    one.add_argument("--model")
    one.add_argument("--C", type=float)
    one.add_argument("--n-estimators", type=int, dest="n_estimators")
    one.add_argument("--min-samples-leaf", type=int, dest="min_samples_leaf")
    one.add_argument("--seed", type=int)
    one.add_argument("--threshold", type=float)
    one.add_argument("--save", action="store_true", help="save a new model version")
    one.add_argument("--note", default="", help="a note saved with the version")

    many = sub.add_parser(
        "sweep", help="run the sweep, choose, score the test once", allow_abbrev=False
    )
    many.add_argument("--plan", default="configs/sweep.yaml")
    many.add_argument("--save", action="store_true", help="save the chosen model")

    args = ap.parse_args(argv)
    load_dotenv()
    try:
        (sweep if args.command == "sweep" else train_one)(args, os.environ)
    except ConfigError as err:
        sys.exit(f"Settings error: {err}")


if __name__ == "__main__":
    main()
