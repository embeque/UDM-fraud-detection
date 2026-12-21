"""Smoke tests for the Phase 0 project setup."""

import sys

import pandas as pd
import sklearn

from src import config


def test_python_version_is_312() -> None:
    """The project runs on Python 3.12 as required by R1."""
    assert sys.version_info[:2] == (3, 12)


def test_core_libraries_import() -> None:
    """The core data-mining libraries import and report versions."""
    assert pd.__version__
    assert sklearn.__version__


def test_config_paths_are_relative_to_project_root() -> None:
    """All configured paths stay inside the project folder (R2)."""
    paths = [
        config.DATA_RAW_DIR,
        config.DATA_GENERATED_DIR,
        config.DATA_SAMPLE_DIR,
        config.MODELS_DIR,
        config.RESULTS_DIR,
        config.FIGURES_DIR,
        config.DOCS_DIR,
        config.NOTEBOOKS_DIR,
    ]
    root = config.PROJECT_ROOT.resolve()
    for path in paths:
        assert path.resolve().is_relative_to(root)


def test_seed_is_fixed() -> None:
    """The project seed is fixed at 42 (R4)."""
    assert config.SEED == 42
