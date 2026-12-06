"""Settings that live outside the code.

Precedence, from weakest to strongest:
    defaults in this file < a YAML file < STATIONWATCH_* environment variables
    < values passed on the command line
"""

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

ENV_PREFIX = "STATIONWATCH_"
MODELS = ("logreg", "forest")


class ConfigError(ValueError):
    """A setting is unknown, has the wrong type or is out of range."""


@dataclass(frozen=True)
class Config:
    seed: int = 42
    model: str = "logreg"
    C: float = 1.0  # logistic regression: inverse regularization strength
    max_iter: int = 2000  # logistic regression: solver iterations
    n_estimators: int = 200  # random forest: number of trees
    min_samples_leaf: int = 1  # random forest: smallest leaf
    threshold: float = 0.5  # warn when the chance of running empty is at least this
    runs_dir: str = "runs"
    registry_dir: str = "registry"
    reports_dir: str = "reports"

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            expected = float if f.type is float else f.type
            ok = isinstance(value, expected) and not isinstance(value, bool)
            if (
                f.type is float
                and isinstance(value, int)
                and not isinstance(value, bool)
            ):
                object.__setattr__(self, f.name, float(value))
                ok = True
            if not ok:
                raise ConfigError(f"{f.name} must be {f.type.__name__}, got {value!r}")
        checks = [
            (self.model in MODELS, f"model must be one of {MODELS}"),
            (self.seed >= 0, "seed must be 0 or more"),
            (self.C > 0, "C must be greater than 0"),
            (self.max_iter >= 1, "max_iter must be at least 1"),
            (self.n_estimators >= 1, "n_estimators must be at least 1"),
            (self.min_samples_leaf >= 1, "min_samples_leaf must be at least 1"),
            (0 < self.threshold < 1, "threshold must be between 0 and 1"),
        ]
        for ok, message in checks:
            if not ok:
                raise ConfigError(f"{message}; check your settings")

    def as_dict(self):
        return asdict(self)


NAMES = tuple(f.name for f in fields(Config))
TYPES = {f.name: f.type for f in fields(Config)}


def _convert(name, text, source):
    """Turn a string from the environment into the type the field expects."""
    try:
        return TYPES[name](text)
    except ValueError:
        raise ConfigError(
            f"{source} must be {TYPES[name].__name__}, got {text!r}"
        ) from None


def _check_names(names, source):
    unknown = sorted(set(names) - set(NAMES))
    if unknown:
        raise ConfigError(
            f"unknown setting(s) {unknown} in {source}; "
            f"known settings are {list(NAMES)}"
        )


def load_config(path=None, overrides=None, environ=None):
    """Build a checked Config from defaults, a YAML file, the environment and
    command-line overrides, in that order."""
    values = {}
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ConfigError(f"{path} must contain 'name: value' lines")
        _check_names(loaded, path)
        values.update(loaded)

    environ = os.environ if environ is None else environ
    env_names = {
        key[len(ENV_PREFIX) :].lower(): key
        for key in environ
        if key.startswith(ENV_PREFIX)
    }
    env_names = {("C" if name == "c" else name): key for name, key in env_names.items()}
    _check_names(env_names, "the environment (STATIONWATCH_* variables)")
    for name, key in env_names.items():
        values[name] = _convert(name, environ[key], key)

    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    _check_names(overrides, "the command line")
    values.update(overrides)
    return Config(**values)


def load_dotenv(path=".env"):
    """Copy KEY=VALUE lines from .env into the environment; real variables win."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
