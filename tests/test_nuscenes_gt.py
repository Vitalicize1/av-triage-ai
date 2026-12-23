"""Validate the projected nuScenes ground-truth CSV."""

from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "outputs" / "gt_boxes.csv"
EXPECTED = [
    "image",
    "scene",
    "is_night",
    "is_rain",
    "gt_class",
    "x1",
    "y1",
    "x2",
    "y2",
    "box_area",
    "in_frame_ratio",
    "distance_m",
    "visibility",
]


@pytest.fixture(scope="module")
def df():
    if not CSV.exists():
        pytest.skip("Run `python src/nuscenes_gt.py` first")
    return pd.read_csv(CSV)


def test_columns(df):
    assert list(df.columns) == EXPECTED


def test_boxes_are_inside_cam_front_image(df):
    for column in ("x1", "x2"):
        assert df[column].between(0, 1600).all()
    for column in ("y1", "y2"):
        assert df[column].between(0, 900).all()
    assert (df["x2"] > df["x1"]).all()
    assert (df["y2"] > df["y1"]).all()


def test_distances_are_positive(df):
    assert (df["distance_m"] > 0).all()


def test_in_frame_ratio_is_bounded(df):
    assert df["in_frame_ratio"].between(0, 1).all()

