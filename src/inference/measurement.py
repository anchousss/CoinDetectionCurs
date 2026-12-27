from dataclasses import dataclass

@dataclass
class CoinMeasurement:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    diameter_px: float
    diameter_mm: float | None = None

def bbox_to_diameter_px(bbox: tuple[float, float, float, float]) -> float:
    """Диаметр монеты как среднее ширины и высоты bbox."""
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    return (w + h) / 2.0

def diameter_px_to_mm(diameter_px: float, px_per_mm: float) -> float:
    if px_per_mm <= 0:
        raise ValueError("px_per_mm must be positive")
    return diameter_px / px_per_mm