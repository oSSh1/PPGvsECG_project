"""Общие фикстуры: настройки берутся из `v0.yaml`, как в рабочем коде.

Дефолтов в датаклассах больше нет, поэтому тестам нужен тот же источник
настроек, что и коду. Путь до корня ищется вверх по дереву, а не через
`parents[N]`: тесты лежат на разной глубине.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from analysis.common.pairs.match import PairConfig
from analysis.task1.mask.build_mask import MaskConfig
from analysis.task1.mask.ecg_reliability import ReliabilityConfig
from analysis.task1.metrics.windows.metrics import WindowConfig


def project_root() -> Path:
    """Корень проекта — каталог с `pyproject.toml`."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("не найден корень проекта: рядом нет pyproject.toml")


def load_v0() -> dict:
    """Весь `v0.yaml` как словарь."""
    path = project_root() / "analysis/config/v0.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def v0() -> dict:
    return load_v0()


@pytest.fixture(scope="session")
def pairs_cfg(v0) -> PairConfig:
    return PairConfig.from_config(v0["pairs"])


@pytest.fixture(scope="session")
def mask_cfg(v0) -> MaskConfig:
    return MaskConfig.from_config(v0["mask"])


@pytest.fixture(scope="session")
def window_cfg(v0) -> WindowConfig:
    return WindowConfig.from_config(v0["windows"])


@pytest.fixture(scope="session")
def rel_cfg(v0) -> ReliabilityConfig:
    return ReliabilityConfig.from_config(v0["ecg"])


def mask_config(**overrides) -> MaskConfig:
    """Настройки маски с точечными изменениями для конкретного теста."""
    return MaskConfig.from_config({**load_v0()["mask"], **overrides})


def window_config(**overrides) -> WindowConfig:
    """Настройки окон с точечными изменениями."""
    return WindowConfig.from_config({**load_v0()["windows"], **overrides})


def pair_config(**overrides) -> PairConfig:
    """Настройки пар с точечными изменениями."""
    return PairConfig.from_config({**load_v0()["pairs"], **overrides})


def reliability_config(**overrides) -> ReliabilityConfig:
    """Настройки второго детектора с точечными изменениями."""
    return ReliabilityConfig.from_config({**load_v0()["ecg"], **overrides})
