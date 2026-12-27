"""Обёртка над YOLO26n для детекции монет и расчёта диаметра."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from ultralytics import YOLO

from configs.settings import CONF_THRESHOLD, IOU_THRESHOLD, MODEL_PATH

logger = logging.getLogger(__name__)


class DetectorError(RuntimeError):
    """Ошибка загрузки модели или инференса."""


@dataclass(frozen=True)
class CoinMeasurement:
    """Результат по одной обнаруженной монете."""
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 в пикселях
    confidence: float
    diameter_px: float
    diameter_mm: float | None = None

    def as_dict(self) -> dict:
        return {
            "bbox": list(self.bbox),
            "confidence": round(self.confidence, 4),
            "diameter_px": round(self.diameter_px, 2),
            "diameter_mm": (
                round(self.diameter_mm, 2)
                if self.diameter_mm is not None
                else None
            ),
        }


def bbox_to_diameter_px(bbox: tuple[float, float, float, float]) -> float:
    """Диаметр круглой монеты как среднее ширины и высоты bbox."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return 0.0
    return (w + h) / 2.0


def diameter_px_to_mm(diameter_px: float, px_per_mm: float) -> float:
    """Перевод диаметра из пикселей в миллиметры."""
    if px_per_mm <= 0:
        raise ValueError("px_per_mm должен быть положительным.")
    return diameter_px / px_per_mm


class CoinDetector:
    """Детектор монет на базе YOLO26n."""

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        conf: float = CONF_THRESHOLD,
        iou: float = IOU_THRESHOLD,
        max_aspect_ratio: float = 1.4,
        max_area_ratio: float = 0.6,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise DetectorError(
                f"Файл весов не найден: {model_path}. "
                f"Сначала обучите модель (src/training/train.py) "
                f"или укажите корректный путь."
            )
        try:
            self.model = YOLO(str(model_path))
        except Exception as exc:  # noqa: BLE001
            raise DetectorError(f"Не удалось загрузить модель: {exc}") from exc

        self.conf = conf
        self.iou = iou
        # Геометрические пороги для отсева нефизичных bbox
        self.max_aspect_ratio = max_aspect_ratio
        self.max_area_ratio = max_area_ratio

        logger.info(
            "Модель загружена: %s (conf=%.2f, iou=%.2f)",
            model_path, conf, iou,
        )

    # ------------------------------------------------------------------ API
    def detect(
        self,
        image: Image.Image | np.ndarray | str | Path,
        px_per_mm: float | None = None,
    ) -> list[CoinMeasurement]:
        """Возвращает список измерений по всем обнаруженным монетам."""
        if px_per_mm is not None and px_per_mm <= 0:
            raise ValueError("px_per_mm должен быть положительным.")

        try:
            results = self.model.predict(
                source=image,
                conf=self.conf,
                iou=self.iou,
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001
            raise DetectorError(f"Ошибка инференса: {exc}") from exc

        if not results:
            return []

        res = results[0]
        img_h, img_w = res.orig_shape
        return list(self._parse_boxes(res.boxes, px_per_mm, img_w, img_h))

    # --------------------------------------------------------------- helpers
    def _parse_boxes(
        self,
        boxes,
        px_per_mm: float | None,
        img_w: int,
        img_h: int,
    ) -> Iterable[CoinMeasurement]:
        if boxes is None or len(boxes) == 0:
            return

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()

        for coords, conf in zip(xyxy, confs):
            x1, y1, x2, y2 = map(float, coords)
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue

            # 1) Монета должна быть близка к кругу
            aspect = max(w, h) / min(w, h)
            if aspect > self.max_aspect_ratio:
                logger.debug(
                    "Отброшен вытянутый bbox: aspect=%.2f (%.1fx%.1f)",
                    aspect, w, h,
                )
                continue

            # 2) Один объект не может занимать почти весь кадр
            area_ratio = (w * h) / float(img_w * img_h)
            if area_ratio > self.max_area_ratio:
                logger.debug(
                    "Отброшен гигантский bbox: area_ratio=%.2f (%.1fx%.1f)",
                    area_ratio, w, h,
                )
                continue

            d_px = bbox_to_diameter_px((x1, y1, x2, y2))
            d_mm = diameter_px_to_mm(d_px, px_per_mm) if px_per_mm else None
            yield CoinMeasurement(
                bbox=(x1, y1, x2, y2),
                confidence=float(conf),
                diameter_px=d_px,
                diameter_mm=d_mm,
            )