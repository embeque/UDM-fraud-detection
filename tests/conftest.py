"""Shared pytest fixtures for the test suite."""

import pandas as pd
import pytest

from src import config
from src.generator import generate_transactions


@pytest.fixture(scope="session")
def generated() -> pd.DataFrame:
    """Generate the default Experiment A dataset once for all tests."""
    return generate_transactions(seed=config.SEED)
