import pytest

from src.training.metrics import (
    bbox_to_diameter,
    diameter_errors,
    greedy_match,
    iou,
    summarize_errors,
)


def test_iou_identical():
    box = (0, 0, 10, 10)
    assert iou(box, box) == pytest.approx(1.0)


def test_iou_disjoint():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)


def test_iou_half_overlap():
    a = (0, 0, 10, 10)
    b = (5, 0, 15, 10)
    # пересечение 5x10=50, объединение 100+100-50=150
    assert iou(a, b) == pytest.approx(50 / 150)


def test_bbox_to_diameter():
    assert bbox_to_diameter((0, 0, 100, 100)) == pytest.approx(100.0)
    assert bbox_to_diameter((0, 0, 100, 80)) == pytest.approx(90.0)


def test_greedy_match_basic():
    gt = [(0, 0, 10, 10)]
    pred = [(0, 0, 10, 10), (50, 50, 60, 60)]
    matches, fn, fp = greedy_match(gt, pred, 0.5)
    assert matches == [(0, 0)]
    assert fn == []
    assert fp == [1]


def test_diameter_errors_and_summary():
    gt = [(0, 0, 100, 100), (200, 200, 300, 300)]
    pred = [(2, 0, 102, 100), (200, 200, 290, 300)]
    errors, fn, fp = diameter_errors("img.jpg", gt, pred, 0.5)
    assert len(errors) == 2
    assert fn == [] and fp == []
    s = summarize_errors(errors)
    assert s["count"] == 2
    assert s["mae_px"] == pytest.approx((0.0 + 5.0) / 2)