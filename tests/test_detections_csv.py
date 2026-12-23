"""Check that outputs/detections.csv is well formed."""

from pathlib import Path

import pandas as pd
import pytest


CSV = Path("outputs/detections.csv")
EXPECTED = ["image", "class_name", "confidence", "x1", "y1", "x2", "y2", "box_area"]


@pytest.fixture(scope="module")
def df():
    if not CSV.exists():
        pytest.skip("Run `python src/batch_detect.py` first")
    return pd.read_csv(CSV)


def test_columns(df):
    assert list(df.columns) == EXPECTED


def test_not_empty(df):
    assert len(df) > 0, "No detections at all; check the images folder"


def test_no_empty_cells(df):
    assert not df.isnull().values.any()


def test_values_make_sense(df):
    assert df["confidence"].between(0, 1).all()
    assert (df["x2"] > df["x1"]).all() and (df["y2"] > df["y1"]).all()
    assert (df["box_area"] > 0).all()

