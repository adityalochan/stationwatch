"""The run log records each run and can find the best one."""

from stationwatch.tracking import RunLog


def test_run_log_records_runs_and_finds_the_best(tmp_path):
    log = RunLog(tmp_path / "runs")
    assert log.best() is None
    log.record({"model": "logreg"}, {"val_average_precision": 0.61}, "abc")
    best_id = log.record({"model": "forest"}, {"val_average_precision": 0.70}, "abc")
    log.record({"model": "logreg"}, {"val_average_precision": 0.65}, "abc")

    runs = log.runs()
    assert len(runs) == 3
    assert {"run_id", "git_commit", "data_id", "settings", "metrics"} <= set(runs[0])
    assert log.best()["run_id"] == best_id
