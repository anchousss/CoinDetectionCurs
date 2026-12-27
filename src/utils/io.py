"""Утилиты ввода-вывода изображений."""
from __future__ import annotations

import io
from PIL import Image, UnidentifiedImageError

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 МБ
MAX_IMAGE_SIDE = 4096               # защита от гигантских фото


class ImageReadError(ValueError):
    """Ошибка чтения или валидации изображения."""


def load_image_from_bytes(data: bytes) -> Image.Image:
    """Декодирует байты в RGB-изображение с проверками."""
    if not data:
        raise ImageReadError("Пустой файл изображения.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageReadError(
            f"Файл слишком большой: {len(data) / 1024 / 1024:.1f} МБ "
            f"(лимит {MAX_IMAGE_BYTES / 1024 / 1024:.0f} МБ)."
        )
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageReadError(f"Не удалось декодировать изображение: {exc}") from exc

    if max(img.size) > MAX_IMAGE_SIDE:
        raise ImageReadError(
            f"Слишком большое разрешение: {img.size[0]}x{img.size[1]} "
            f"(лимит {MAX_IMAGE_SIDE}px по стороне)."
        )
    return img.convert("RGB")