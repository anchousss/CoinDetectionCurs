"""Оценка модели на test: mAP + MAE диаметра + анализ ошибок."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from ultralytics import YOLO

from src.training.metrics import (
    BBox,
    diameter_errors,
    summarize_errors,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("evaluate")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate coin detector")
    p.add_argument(
        "--model",
        type=Path,
        default=Path("models/coin_yolo_best.pt"),
        help="Обученные веса",
    )
    p.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou-match", type=float, default=0.5,
                   help="Порог IoU для сопоставления GT и предсказания")
    p.add_argument(
        "--px-per-mm",
        type=float,
        default=None,
        help="Если задан — ошибка пересчитывается в мм",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("runs/eval"),
        help="Папка для отчётов",
    )
    return p.parse_args()


def _load_dataset_paths(data_yaml: Path, split: str) -> tuple[Path, Path]:
    """Возвращает (images_dir, labels_dir) для нужного сплита."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = Path(cfg["path"])
    rel = cfg[split]
    images_dir = (base / rel).resolve()
    # .../data/processed/images/test -> .../data/processed/labels/test
    labels_dir = images_dir.parent.parent / "labels" / images_dir.name
    return images_dir, labels_dir


def _read_gt_labels(label_path: Path, img_w: int, img_h: int) -> list[BBox]:
    """Читает YOLO-метки (класс 0, нормированные xywh) -> пиксельные xyxy."""
    if not label_path.exists():
        return []
    boxes: list[BBox] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        if cls_id != 0:
            continue
        cx, cy, w, h = map(float, parts[1:])
        x1 = (cx - w / 2) * img_w
        x2 = (cx + w / 2) * img_w
        y1 = (cy - h / 2) * img_h
        y2 = (cy + h / 2) * img_h
        boxes.append((x1, y1, x2, y2))
    return boxes


def _predict_boxes(model: YOLO, img_path: Path, conf: float) -> list[BBox]:
    res = model.predict(
        source=str(img_path), conf=conf, verbose=False
    )[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []
    xyxy = res.boxes.xyxy.cpu().numpy()
    return [tuple(map(float, r)) for r in xyxy]


def official_val(model: YOLO, data_yaml: Path, split: str) -> dict:
    """Официальные метрики Ultralytics: mAP, precision, recall."""
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        verbose=False,
        plots=True,
    )
    return {
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }


def main() -> None:
    args = parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Не найдены веса: {args.model}")
    if not args.data.exists():
        raise FileNotFoundError(f"Не найден конфиг: {args.data}")

    model = YOLO(str(args.model))
    images_dir, labels_dir = _load_dataset_paths(args.data, args.split)
    logger.info("Сплит '%s': %s", args.split, images_dir)

    # 1) Официальные метрики
    val_metrics = official_val(model, args.data, args.split)
    logger.info("mAP50=%.4f | mAP50-95=%.4f | P=%.4f | R=%.4f",
                val_metrics["map50"], val_metrics["map50_95"],
                val_metrics["precision"], val_metrics["recall"])

    # 2) Свой проход: MAE диаметра + пропуски/ложные
    all_errors = []
    false_negatives = []  # GT без предсказания
    false_positives = []  # предсказания без GT
    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    for img_path in image_files:
        with Image.open(img_path) as im:
            w, h = im.size
        label_path = labels_dir / f"{img_path.stem}.txt"
        gt = _read_gt_labels(label_path, w, h)
        pred = _predict_boxes(model, img_path, args.conf)

        errors, fn_idx, fp_idx = diameter_errors(
            img_path.name, gt, pred, args.iou_match
        )
        all_errors.extend(errors)

        for i in fn_idx:
            false_negatives.append({
                "image": img_path.name,
                "bbox": list(gt[i]),
                "diameter_px": float((gt[i][2] - gt[i][0] + gt[i][3] - gt[i][1]) / 2),
            })
        for i in fp_idx:
            false_positives.append({
                "image": img_path.name,
                "bbox": list(pred[i]),
            })

    summary = summarize_errors(all_errors)
    logger.info(
        "Сопоставлено: %d | MAE=%.2f px | медиана=%.2f px | P95=%.2f px | "
        "MAE_rel=%.2f%% | FN=%d | FP=%d",
        summary["count"], summary["mae_px"] or 0,
        summary["median_px"] or 0, summary["p95_px"] or 0,
        summary["mae_rel_pct"] or 0,
        len(false_negatives), len(false_positives),
    )

    # 3) Опционально — в мм
    if args.px_per_mm:
        k = args.px_per_mm
        summary["px_per_mm"] = k
        summary["mae_mm"] = (
            summary["mae_px"] / k if summary["mae_px"] is not None else None
        )
        logger.info("MAE в мм (при %.3f px/мм): %.2f мм",
                    k, summary["mae_mm"] or 0)

    # 4) Сохранение отчётов
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "model": str(args.model),
        "split": args.split,
        "conf": args.conf,
        "iou_match": args.iou_match,
        "official_val": val_metrics,
        "diameter": summary,
        "num_images": len(image_files),
        "num_fn": len(false_negatives),
        "num_fp": len(false_positives),
    }
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out / "false_negatives.json").write_text(
        json.dumps(false_negatives, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out / "false_positives.json").write_text(
        json.dumps(false_positives, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # CSV с ошибками по каждой паре — удобно строить графики в ноутбуке
    import csv
    with (args.out / "diameter_errors.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "image", "gt_diameter_px", "pred_diameter_px",
            "abs_error_px", "rel_error_pct",
        ])
        for e in all_errors:
            writer.writerow([
                e.image, round(e.gt_diameter_px, 2),
                round(e.pred_diameter_px, 2),
                round(e.abs_error_px, 2),
                round(e.rel_error_pct, 2),
            ])

    logger.info("Отчёты сохранены в %s", args.out)


if __name__ == "__main__":
    main()