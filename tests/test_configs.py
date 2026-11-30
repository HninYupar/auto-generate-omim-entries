"""The shipped configs: each loads, and each says what it runs with."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from sheldon.core.config import Config
from sheldon.engines import get as get_engine

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ALL = sorted(
    [CONFIGS / "default.yaml", CONFIGS / "pilot.yaml", *(CONFIGS / "omim").glob("*.yaml"), *(CONFIGS / "omim" / "eval").glob("*.yaml")]
)
OMIM = CONFIGS / "omim"


@pytest.mark.parametrize("path", ALL, ids=lambda p: p.name)
def test_every_config_loads_and_states_its_settings(path):
    cfg = Config.load(path)
    text = path.read_text()
    assert cfg.effort == "default" and re.search(r"^effort: default", text, re.M)
    assert cfg.params.get("web_tools") is False
    if path.parent in (OMIM, OMIM / "eval"):
        assert re.search(r"^  network_jail: (true|false)", text, re.M)
    if cfg.method == "sheldon":
        assert re.search(r"^  finalize: (ranked|evidence)", text, re.M)
    get_engine(cfg.engine, **{"reasoning": cfg.effort, **(cfg.params.get("engine_params") or {})})
