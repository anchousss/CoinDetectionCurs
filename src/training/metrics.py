"""Метрики сопоставления предсказаний с разметкой и ошибки диаметра."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2


def bbox_to_diameter(box: BBox) -> float:
    """Диаметр круглого объекта как среднее ширины и высоты bbox."""
    x1, y1, x2, y2 = box
    return ((x2 - x1) + (y2 - y1)) / 2.0


def iou(a: BBox, b: BBox) -> float:
    """Intersection over Union двух прямоугольников."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def greedy_match(
    gt_boxes: list[BBox],
    pred_boxes: list[BBox],
    iou_threshold: float = 0.5,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Жадный матчинг GT и предсказаний по убыванию IoU.

    Возвращает:
        matches: список пар (gt_idx, pred_idx)
        unmatched_gt: индексы GT без пары (пропуски / FN)
        unmatched_pred: индексы предсказаний без пары (ложные / FP)
    """
    if not gt_boxes or not pred_boxes:
        return [], list(range(len(gt_boxes))), list(range(len(pred_boxes)))

    pairs: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gt_boxes):
        for pi, p in enumerate(pred_boxes):
            v = iou(g, p)
            if v >= iou_threshold:
                pairs.append((v, gi, pi))
    pairs.sort(reverse=True)

    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, gi, pi in pairs:
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        matches.append((gi, pi))

    unmatched_gt = [i for i in range(len(gt_boxes)) if i not in used_gt]
    unmatched_pred = [i for i in range(len(pred_boxes)) if i not in used_pred]
    return matches, unmatched_gt, unmatched_pred


@dataclass
class DiameterError:
    """Ошибка диаметра по одной сопоставленной паре."""
    image: str
    gt_diameter_px: float
    pred_diameter_px: float
    abs_error_px: float
    rel_error_pct: float


def diameter_errors(
    image_name: str,
    gt_boxes: list[BBox],
    pred_boxes: list[BBox],
    iou_threshold: float = 0.5,
) -> tuple[list[DiameterError], list[int], list[int]]:
    """Считает ошибки диаметра для сопоставленных пар."""
    matches, fn_gt, fp_pred = greedy_match(gt_boxes, pred_boxes, iou_threshold)
    errors: list[DiameterError] = []
    for gi, pi in matches:
        d_gt = bbox_to_diameter(gt_boxes[gi])
        d_pred = bbox_to_diameter(pred_boxes[pi])
        if d_gt <= 0:
            continue
        abs_err = abs(d_pred - d_gt)
        errors.append(
            DiameterError(
                image=image_name,
                gt_diameter_px=d_gt,
                pred_diameter_px=d_pred,
                abs_error_px=abs_err,
                rel_error_pct=100.0 * abs_err / d_gt,
            )
        )
    return errors, fn_gt, fp_pred


def summarize_errors(errors: list[DiameterError]) -> dict:
    """Агрегированные метрики по списку ошибок."""
    if not errors:
        return {
            "count": 0,
            "mae_px": None,
            "median_px": None,
            "p95_px": None,
            "mae_rel_pct": None,
        }
    abs_px = np.array([e.abs_error_px for e in errors], dtype=float)
    rel = np.array([e.rel_error_pct for e in errors], dtype=float)
    return {
        "count": len(errors),
        "mae_px": float(abs_px.mean()),
        "median_px": float(np.median(abs_px)),
        "p95_px": float(np.percentile(abs_px, 95)),
        "mae_rel_pct": float(rel.mean()),
    }