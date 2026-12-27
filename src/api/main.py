"""REST API для детектирования монет и оценки диаметра."""
from __future__ import annotations

import base64
import io
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageDraw

from src.api.schemas import (
    CalibrateResponse,
    CoinOut,
    HealthResponse,
    PredictResponse,
)
from src.inference.calibration import compute_scale
from src.inference.detector import (
    CoinDetector,
    CoinMeasurement,
    DetectorError,
    diameter_px_to_mm,
)
from src.utils.io import ImageReadError, load_image_from_bytes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("coin_api")

# ----------------------------------------------------------------- Глобалы
detector: CoinDetector | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загружаем модель один раз при старте приложения."""
    global detector
    try:
        detector = CoinDetector()
        logger.info("Модель успешно загружена при старте.")
    except DetectorError as exc:
        logger.error("Не удалось загрузить модель: %s", exc)
        detector = None
    yield
    detector = None


app = FastAPI(
    title="Coin Detector API",
    description="Детектирование монет и оценка их диаметра по фотографии.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------- helpers
def _require_detector() -> CoinDetector:
    if detector is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Модель не загружена. Проверьте наличие файла весов.",
        )
    return detector


def _to_coin_out(
    c: CoinMeasurement,
    px_per_mm: float | None = None,
) -> CoinOut:
    """Преобразует внутренний объект в схему, досчитывая мм при наличии масштаба."""
    d_mm = c.diameter_mm
    if d_mm is None and px_per_mm is not None:
        d_mm = diameter_px_to_mm(c.diameter_px, px_per_mm)
    return CoinOut(
        bbox=list(c.bbox),
        confidence=c.confidence,
        diameter_px=c.diameter_px,
        diameter_mm=d_mm,
    )


def _draw_annotations(
    image: Image.Image,
    coins: list[CoinMeasurement],
    px_per_mm: float | None = None,
    reference_bbox: tuple[float, float, float, float] | None = None,
) -> str:
    """Рисует bbox и подписи, возвращает PNG в base64."""
    img = image.copy()
    draw = ImageDraw.Draw(img)
    for c in coins:
        x1, y1, x2, y2 = c.bbox
        is_ref = reference_bbox is not None and tuple(c.bbox) == tuple(reference_bbox)
        color = (0, 128, 255) if is_ref else (255, 0, 0)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        d_mm = c.diameter_mm
        if d_mm is None and px_per_mm is not None:
            d_mm = diameter_px_to_mm(c.diameter_px, px_per_mm)

        label = f"{d_mm:.1f} mm" if d_mm is not None else f"{c.diameter_px:.0f} px"
        if is_ref:
            label = f"REF: {label}"
        draw.text((x1, max(y1 - 14, 0)), label, fill=color)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def _read_upload(file: UploadFile) -> Image.Image:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Ожидается изображение, получено: {file.content_type}",
        )
    data = await file.read()
    try:
        return load_image_from_bytes(data)
    except ImageReadError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc


# ------------------------------------------------------------- эндпоинты
@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=detector is not None,
    )


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
async def predict(
    file: UploadFile = File(..., description="Фото монет (jpg/png)."),
    px_per_mm: float | None = Form(
        None, description="Масштаб px/мм. Если не задан — диаметр только в пикселях."
    ),
    annotate: bool = Query(
        False, description="Вернуть изображение с нарисованными bbox (base64 PNG)."
    ),
) -> PredictResponse:
    det = _require_detector()
    image = await _read_upload(file)

    try:
        coins = det.detect(image, px_per_mm=px_per_mm)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except DetectorError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc

    logger.info("Найдено монет: %d (px_per_mm=%s)", len(coins), px_per_mm)

    return PredictResponse(
        coins=[_to_coin_out(c, px_per_mm) for c in coins],
        count=len(coins),
        px_per_mm=px_per_mm,
        annotated_image_b64=(
            _draw_annotations(image, coins, px_per_mm=px_per_mm)
            if annotate
            else None
        ),
    )


@app.post("/calibrate", response_model=CalibrateResponse, tags=["inference"])
async def calibrate(
    file: UploadFile = File(..., description="Фото с эталонной монетой."),
    reference_diameter_mm: float = Form(
        ..., gt=0, description="Известный диаметр эталонной монеты, мм."
    ),
) -> CalibrateResponse:
    det = _require_detector()
    image = await _read_upload(file)

    try:
        coins = det.detect(image)
    except DetectorError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc

    if not coins:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="На изображении не найдено ни одной монеты.",
        )

    # Эталон — самая уверенная монета
    reference = max(coins, key=lambda c: c.confidence)
    try:
        px_per_mm = compute_scale(reference.bbox, reference_diameter_mm)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc

    if len(coins) > 1:
        logger.warning(
            "Калибровка по фото с %d монетами: эталон выбран по max confidence",
            len(coins),
        )

    logger.info(
        "Калибровка: эталон %.2f мм, px_per_mm=%.3f (найдено монет: %d)",
        reference_diameter_mm, px_per_mm, len(coins),
    )

    return CalibrateResponse(
        px_per_mm=px_per_mm,
        reference_coin=_to_coin_out(reference, px_per_mm),
        coins=[_to_coin_out(c, px_per_mm) for c in coins],
    )
