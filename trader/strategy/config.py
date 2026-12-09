"""Strategy configuration loaded from YAML, accessible as attributes (cfg.risk.min_rr)."""
from pathlib import Path

import yaml

from trader.config import ROOT

DEFAULT_PATH = ROOT / "config" / "strategy.yaml"


class Cfg:
    def __init__(self, data: dict):
        self._data = data
        for k, v in data.items():
            setattr(self, k, Cfg(v) if isinstance(v, dict) else v)

    def __getitem__(self, key):
        return self._data[key]

    def to_dict(self) -> dict:
        return self._data


def load_config(path: str | Path | None = None) -> Cfg:
    with open(path or DEFAULT_PATH, encoding="utf-8") as f:
        return Cfg(yaml.safe_load(f))
