"""Оценка точности измерения диаметра на калиброванном мини-наборе монет.

Сценарий:
1. Калибровочное фото — одна монета (или эталон) известного диаметра,
   снятая при той же дистанции/настройках камеры, что и тестовые фото.
2. Тестовые фото — снимки монет с известными из каталога диаметрами
   (например, 1 руб. = 20.5 мм, 5 руб. = 25.0 мм).
3. gt.json — соответствие "файл → диаметр(ы) в мм".

Использование:
    # Калибровка по отдельному фото
    python -m src.training.calibrated_eval \
        --images data/calibration/test_single \
        --gt data/calibration/gt_single.json \
        --calibration-image data/calibration/calib_single.jpg \
        --ref-diameter-mm 20.5 \
        --out runs/eval_single

    # Или если px_per_mm уже известен
    python -m src.training.calibrated_eval \
        --images data/calibration/test_single \
        --gt data/calibration/gt_single.json \
        --px-per-mm 10.0
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from src.inference.detector import CoinDetector, CoinMeasurement

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("calib_eval")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ----------------------------------------------------------- GT-парсинг
def _extract_diameters(value) -> list[float]:
    """Приводит любое представление GT к списку диаметров в мм."""
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, list):
        return [float(v) for v in value]
    if isinstance(value, dict):
        if "diameter_mm" in value:
            return [float(value["diameter_mm"])]
        if "diameters_mm" in value:
            return [float(v) for v in value["diameters_mm"]]
    raise ValueError(f"Неподдерживаемый формат GT: {value!r}")


def load_gt(gt_path: Path) -> dict[str, list[float]]:
    raw = json.loads(gt_path.read_text(encoding="utf-8"))
    return {name: _extract_diameters(val) for name, val in raw.items()}


# ------------------------------------------------------- сопоставление
def match_diameters(
    pred_mm: list[float], gt_mm: list[float]
) -> tuple[list[tuple[float, float]], list[float], list[float]]:
    """Жадное сопоставление по близости значений (|pred − gt|).

    Возвращает:
        pairs: список (pred_mm, gt_mm)
        unmatched_pred: предсказания без пары
        unmatched_gt: GT без пары
    """
    pairs_candidates: list[tuple[float, int, int]] = []
    for pi, p in enumerate(pred_mm):
        for gi, g in enumerate(gt_mm):
            pairs_candidates.append((abs(p - g), pi, gi))
    pairs_candidates.sort()

    used_p: set[int] = set()
    used_g: set[int] = set()
    pairs: list[tuple[float, float]] = []
    for _, pi, gi in pairs_candidates:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        pairs.append((pred_mm[pi], gt_mm[gi]))

    unmatched_p = [pred_mm[i] for i in range(len(pred_mm)) if i not in used_p]
    unmatched_g = [gt_mm[i] for i in range(len(gt_mm)) if i not in used_g]
    return pairs, unmatched_p, unmatched_g


# ----------------------------------------------------------- калибровка
def calibrate_from_image(
    detector: CoinDetector,
    image_path: Path,
    ref_diameter_mm: float,
) -> float:
    """Считает px_per_mm по калибровочному фото с одной эталонной монетой."""
    if not image_path.exists():
        raise FileNotFoundError(f"Калибровочное фото не найдено: {image_path}")
    with Image.open(image_path) as im:
        image = im.convert("RGB")
    coins = detector.detect(image)
    if not coins:
        raise RuntimeError(
            f"На калибровочном фото {image_path.name} монеты не обнаружены. "
            f"Проверьте, что монета в фокусе и достаточно крупная."
        )
    ref = max(coins, key=lambda c: c.confidence)
    px_per_mm = ref.diameter_px / ref_diameter_mm
    logger.info(
        "Калибровка по %s: d_px=%.1f, ref=%.2f мм → px_per_mm=%.3f",
        image_path.name, ref.diameter_px, ref_diameter_mm, px_per_mm,
    )
    return px_per_mm


# --------------------------------------------------------------- отчёт
@dataclass
class ImageResult:
    image: str
    gt_mm: list[float]
    pred_mm: list[float]
    pairs: list[tuple[float, float]]       # (pred, gt)
    unmatched_pred: list[float]
    unmatched_gt: list[float]

    @property
    def abs_errors(self) -> list[float]:
        return [abs(p - g) for p, g in self.pairs]

    @property
    def rel_errors_pct(self) -> list[float]:
        return [100.0 * abs(p - g) / g for p, g in self.pairs if g > 0]


def summarize(results: list[ImageResult]) -> dict:
    all_abs: list[float] = []
    all_rel: list[float] = []
    total_pairs = 0
    total_unmatched_pred = 0
    total_unmatched_gt = 0

    for r in results:
        all_abs.extend(r.abs_errors)
        all_rel.extend(r.rel_errors_pct)
        total_pairs += len(r.pairs)
        total_unmatched_pred += len(r.unmatched_pred)
        total_unmatched_gt += len(r.unmatched_gt)

    if not all_abs:
        return {
            "images": len(results),
            "matched_pairs": 0,
            "mae_mm": None,
            "median_mm": None,
            "p95_mm": None,
            "mae_rel_pct": None,
            "max_error_mm": None,
            "unmatched_pred": total_unmatched_pred,
            "unmatched_gt": total_unmatched_gt,
        }

    arr = np.array(all_abs, dtype=float)
    rel = np.array(all_rel, dtype=float)
    return {
        "images": len(results),
        "matched_pairs": total_pairs,
        "mae_mm": float(arr.mean()),
        "median_mm": float(np.median(arr)),
        "p95_mm": float(np.percentile(arr, 95)),
        "max_error_mm": float(arr.max()),
        "mae_rel_pct": float(rel.mean()),
        "unmatched_pred": total_unmatched_pred,
        "unmatched_gt": total_unmatched_gt,
    }


# ------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Калиброванная оценка MAE диаметра (в мм)"
    )
    p.add_argument(
        "--images", type=Path, default=Path("data/calibration/test"),
        help="Папка с тестовыми фото монет",
    )
    p.add_argument(
        "--gt", type=Path, default=Path("data/calibration/gt.json"),
        help="JSON с истинными диаметрами монет",
    )
    p.add_argument(
        "--calibration-image", type=Path, default=None,
        help="Фото с эталонной монетой для калибровки px_per_mm",
    )
    p.add_argument(
        "--ref-diameter-mm", type=float, default=20.5,
        help="Известный диаметр эталонной монеты, мм (по умолчанию 1 рубль)",
    )
    p.add_argument(
        "--px-per-mm", type=float, default=None,
        help="Готовый масштаб px/мм (альтернатива --calibration-image)",
    )
    p.add_argument(
        "--out", type=Path, default=Path("runs/eval_calibrated"),
        help="Папка для отчётов",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.images.exists():
        raise FileNotFoundError(f"Папка с тестовыми фото не найдена: {args.images}")
    if not args.gt.exists():
        raise FileNotFoundError(f"GT не найден: {args.gt}")
    if args.px_per_mm is None and args.calibration_image is None:
        raise SystemExit(
            "Укажите --px-per-mm ИЛИ --calibration-image (с --ref-diameter-mm)."
        )

    detector = CoinDetector()
    gt = load_gt(args.gt)

    # --- определяем масштаб
    if args.px_per_mm is not None:
        px_per_mm = float(args.px_per_mm)
        calib_info = {"source": "cli", "px_per_mm": px_per_mm}
    else:
        px_per_mm = calibrate_from_image(
            detector, args.calibration_image, args.ref_diameter_mm
        )
        calib_info = {
            "source": "image",
            "calibration_image": str(args.calibration_image),
            "ref_diameter_mm": args.ref_diameter_mm,
            "px_per_mm": px_per_mm,
        }
    logger.info("Используем масштаб: %.3f px/мм", px_per_mm)

    # --- прогон
    results: list[ImageResult] = []
    image_files = sorted(
        p for p in args.images.iterdir()
        if p.suffix.lower() in IMAGE_EXTS
    )

    for img_path in image_files:
        if img_path.name not in gt:
            logger.warning("Нет GT для %s — пропускаю", img_path.name)
            continue

        with Image.open(img_path) as im:
            image = im.convert("RGB")

        coins: list[CoinMeasurement] = detector.detect(image, px_per_mm=px_per_mm)
        pred_mm = [
            float(c.diameter_mm) for c in coins
            if c.diameter_mm is not None
        ]
        gt_mm = gt[img_path.name]

        pairs, unmatched_p, unmatched_g = match_diameters(pred_mm, gt_mm)
        results.append(ImageResult(
            image=img_path.name,
            gt_mm=gt_mm,
            pred_mm=pred_mm,
            pairs=pairs,
            unmatched_pred=unmatched_p,
            unmatched_gt=unmatched_g,
        ))
        logger.info(
            "%-30s | GT=%s | pred=%s | matched=%d",
            img_path.name,
            [round(v, 2) for v in gt_mm],
            [round(v, 2) for v in pred_mm],
            len(pairs),
        )

    # --- сводка
    summary = summarize(results)
    logger.info("=" * 60)
    logger.info("Изображений: %d", summary["images"])
    logger.info("Сопоставлено пар: %d", summary["matched_pairs"])
    logger.info("Несопоставлено: pred=%d, gt=%d",
                summary["unmatched_pred"], summary["unmatched_gt"])
    if summary["mae_mm"] is not None:
        logger.info("MAE  = %.3f мм (медиана %.3f, P95 %.3f, max %.3f)",
                    summary["mae_mm"], summary["median_mm"],
                    summary["p95_mm"], summary["max_error_mm"])
        logger.info("MAE  = %.2f%% (относительная)", summary["mae_rel_pct"])
    logger.info("=" * 60)

    # --- сохранение
    args.out.mkdir(parents=True, exist_ok=True)

    report = {
        "calibration": calib_info,
        "summary": summary,
        "per_image": [
            {
                "image": r.image,
                "gt_mm": r.gt_mm,
                "pred_mm": r.pred_mm,
                "pairs": [
                    {"pred_mm": round(p, 3), "gt_mm": round(g, 3),
                     "abs_error_mm": round(abs(p - g), 3),
                     "rel_error_pct": round(100 * abs(p - g) / g, 2)
                     if g > 0 else None}
                    for p, g in r.pairs
                ],
                "unmatched_pred_mm": r.unmatched_pred,
                "unmatched_gt_mm": r.unmatched_gt,
            }
            for r in results
        ],
    }
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # CSV по каждой паре — удобно вставлять в таблицу пояснительной записки
    with (args.out / "diameter_errors_mm.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "image", "gt_mm", "pred_mm", "abs_error_mm", "rel_error_pct"
        ])
        for r in results:
            for p, g in r.pairs:
                writer.writerow([
                    r.image, round(g, 3), round(p, 3),
                    round(abs(p - g), 3),
                    round(100 * abs(p - g) / g, 2) if g > 0 else "",
                ])

    logger.info("Отчёты сохранены в %s", args.out)


if __name__ == "__main__":
    main()