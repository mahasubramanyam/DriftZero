"""Data quality gates — training must not start unless these pass."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import CATEGORIES, FEATURES, RANGES, TARGET  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data" / "raw_churn.csv"


@pytest.fixture(scope="module")
def df():
    assert DATA.exists(), "Run `python src/generate_data.py` first"
    return pd.read_csv(DATA)


def test_schema_exact(df):
    assert list(df.columns) == FEATURES + [TARGET]


def test_row_count(df):
    assert len(df) >= 5000


def test_null_thresholds(df):
    assert df.isna().mean().max() < 0.01, df.isna().mean()[df.isna().mean() >= 0.01]


def test_target_binary_and_balancedish(df):
    assert set(df[TARGET].unique()) <= {0, 1}
    rate = df[TARGET].mean()
    assert 0.05 < rate < 0.60, f"churn rate {rate:.3f} implausible"


@pytest.mark.parametrize("col", list(RANGES))
def test_numeric_ranges(df, col):
    lo, hi = RANGES[col]
    assert df[col].min() >= lo, (col, df[col].min())
    assert df[col].max() <= hi, (col, df[col].max())


@pytest.mark.parametrize("col,allowed", CATEGORIES.items())
def test_categorical_values(df, col, allowed):
    assert set(df[col].unique()) <= allowed, (col, set(df[col].unique()) - allowed)


def test_no_duplicates(df):
    assert df.duplicated().mean() < 0.01
