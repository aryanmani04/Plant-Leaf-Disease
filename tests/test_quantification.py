"""Automated unit tests for Stage 4: Quantification & Severity Grading (src/quantification.py)."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import QuantificationConfig
from src.quantification import classify_severity, quantify_disease


def test_exact_area_and_severity_percentage() -> None:
    """10,000 leaf pixels and 1,000 lesion pixels must yield exactly 10.0% (Mild)."""
    leaf_mask = np.zeros((200, 200), dtype=np.uint8)
    leaf_mask[50:150, 50:150] = 255  # 100 x 100 = 10,000 pixels

    lesion_mask = np.zeros((200, 200), dtype=np.uint8)
    lesion_mask[60:80, 60:110] = 255  # 20 x 50 = 1,000 pixels

    res = quantify_disease(leaf_mask, lesion_mask, QuantificationConfig(min_spot_area=10))

    assert res.is_valid is True
    assert res.total_leaf_area == 10000
    assert res.lesion_area == 1000
    assert res.healthy_area == 9000
    assert res.severity_percentage == pytest.approx(10.0, abs=1e-6)
    assert res.severity_grade == "Mild"
    assert res.spot_count == 1
    assert res.average_lesion_size == pytest.approx(1000.0)
    assert res.largest_lesion_size == 1000


@pytest.mark.parametrize(
    ("severity_pct", "expected_grade"),
    [
        (0.0, "Healthy"),
        (1.5, "Healthy"),
        (1.99, "Healthy"),
        (2.0, "Mild"),
        (10.0, "Mild"),
        (14.9, "Mild"),
        (14.99, "Mild"),
        (15.0, "Moderate"),
        (27.5, "Moderate"),
        (40.0, "Moderate"),
        (40.01, "Severe"),
        (40.1, "Severe"),
        (100.0, "Severe"),
    ],
)
def test_exact_severity_classification_boundaries(severity_pct: float, expected_grade: str) -> None:
    """Verify every exact boundary specified in Part 7.5."""
    assert classify_severity(severity_pct) == expected_grade


def test_spot_counting_and_min_area_filtering() -> None:
    """Three disjoint spots (two large, one tiny noise speck) should count as 2 spots."""
    leaf_mask = np.full((200, 200), 255, dtype=np.uint8)
    lesion_mask = np.zeros((200, 200), dtype=np.uint8)

    lesion_mask[10:30, 10:30] = 255    # Spot 1: 400 px
    lesion_mask[100:130, 100:120] = 255  # Spot 2: 600 px
    lesion_mask[180:182, 180:182] = 255  # Noise speck: 4 px (below min_spot_area=20)

    res = quantify_disease(leaf_mask, lesion_mask, QuantificationConfig(min_spot_area=20))
    assert res.spot_count == 2
    assert res.largest_lesion_size == 600
    assert res.average_lesion_size == pytest.approx(500.0)


def test_division_by_zero_handled_when_leaf_mask_empty() -> None:
    """An empty leaf mask must not divide by zero and must return is_valid=False."""
    empty_leaf = np.zeros((100, 100), dtype=np.uint8)
    empty_lesion = np.zeros((100, 100), dtype=np.uint8)

    res = quantify_disease(empty_leaf, empty_lesion)
    assert res.is_valid is False
    assert res.total_leaf_area == 0
    assert res.severity_percentage == 0.0
    assert res.error_message is not None


def test_lesion_pixels_outside_leaf_are_excluded() -> None:
    """Quantification must clip any stray lesion pixels outside leaf_mask."""
    leaf_mask = np.zeros((100, 100), dtype=np.uint8)
    leaf_mask[0:50, 0:50] = 255  # 2,500 px

    lesion_mask = np.zeros((100, 100), dtype=np.uint8)
    lesion_mask[0:10, 0:50] = 255    # 500 px INSIDE leaf
    lesion_mask[60:90, 60:90] = 255  # 900 px OUTSIDE leaf

    res = quantify_disease(leaf_mask, lesion_mask)
    assert res.lesion_area == 500
    assert res.severity_percentage == pytest.approx(20.0, abs=1e-6)
    assert res.severity_grade == "Moderate"
