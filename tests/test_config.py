"""Configuration: precedence, and clear errors for bad or misspelled settings."""

import pytest

from stationwatch.config import Config, ConfigError, load_config


@pytest.fixture
def yaml_file(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("model: forest\nn_estimators: 50\nseed: 1\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("use_file", "env", "overrides", "expected_seed"),
    [
        (False, {}, {}, 42),  # default in the code
        (True, {}, {}, 1),  # the file beats the default
        (True, {"STATIONWATCH_SEED": "2"}, {}, 2),  # the environment beats the file
        (True, {"STATIONWATCH_SEED": "2"}, {"seed": 3}, 3),  # the command line wins
    ],
)
def test_precedence(yaml_file, use_file, env, overrides, expected_seed):
    cfg = load_config(yaml_file if use_file else None, overrides, environ=env)
    assert cfg.seed == expected_seed


def test_environment_values_get_the_right_type(yaml_file):
    env = {"STATIONWATCH_C": "0.25", "STATIONWATCH_THRESHOLD": "0.3"}
    cfg = load_config(yaml_file, environ=env)
    assert cfg.C == 0.25 and cfg.threshold == 0.3
    assert cfg.model == "forest" and cfg.n_estimators == 50


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"model": "svm"}, "model must be one of"),
        ({"C": 0}, "C must be greater than 0"),
        ({"threshold": 1.5}, "threshold must be between 0 and 1"),
        ({"n_estimators": 0}, "n_estimators must be at least 1"),
        ({"seed": "seven"}, "seed must be int"),
    ],
)
def test_invalid_settings_stop_with_a_clear_message(settings, message):
    with pytest.raises(ConfigError, match=message):
        load_config(overrides=settings, environ={})


def test_misspelled_setting_in_a_file_is_refused(tmp_path):
    path = tmp_path / "typo.yaml"
    path.write_text("n_estimator: 100\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"unknown setting\(s\) \['n_estimator'\]"):
        load_config(path, environ={})


def test_misspelled_environment_variable_is_refused():
    with pytest.raises(ConfigError, match="treshold"):
        load_config(environ={"STATIONWATCH_TRESHOLD": "0.4"})


def test_bad_environment_value_names_the_variable():
    with pytest.raises(ConfigError, match="STATIONWATCH_SEED must be int"):
        load_config(environ={"STATIONWATCH_SEED": "abc"})


def test_config_is_frozen():
    with pytest.raises(AttributeError):
        Config().seed = 1
