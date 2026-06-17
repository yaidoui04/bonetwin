from __future__ import annotations

from pathlib import Path

import pytest

from bonetwin.recorder.config import load_config
from bonetwin.recorder.schema import Config

_SMOKE = Path(__file__).resolve().parents[1] / "configs" / "experiment" / "_smoke.yaml"


@pytest.fixture()
def smoke_config() -> Config:
    return load_config(_SMOKE)
