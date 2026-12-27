# Coin Detector API — документация

REST API для детектирования монет на изображениях и оценки их диаметра в пикселях и миллиметрах.

- **Базовый URL:** `http://localhost:8000`
- **Формат данных:** `application/json`, загрузка файлов — `multipart/form-data`
- **Интерактивная документация (Swagger UI):** `http://localhost:8000/docs`
- **OpenAPI-схема:** `http://localhost:8000/openapi.json`
- **Аутентификация:** не требуется (учебный проект)
- **CORS:** разрешён для всех источников (настраивается в `src/api/main.py`)

## Запуск

```bash
# веса должны лежать в models/yolo26n_coins.pt (или поправьте MODEL_PATH в configs/settings.py)
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

Модель загружается один раз при старте приложения (lifespan). Если файл весов не найден, сервер запускается, но эндпоинты инференса возвращают `503`.

## Ограничения на входные изображения

- Тип: `image/*` (`jpg`, `jpeg`, `png`)
- Размер файла: до **10 МБ**
- Максимальная сторона: до **4096 px**
- Изображение декодируется и приводится к RGB

Нарушения возвращают `400` (невалидный файл/размер) или `415` (неподдерживаемый тип).

## Постобработка детектора

Перед возвратом результатов детектор отбрасывает нефизичные рамки:
- `max(w, h) / min(w, h) > 1.4` — монета должна быть близка к кругу;
- площадь bbox > 60% площади кадра — отсев гигантских ложных боксов.

---

## 1. `GET /health`

Проверка доступности сервиса и статуса загрузки модели.

**Ответ `200 OK`:**

```json
{
  "status": "ok",
  "model_loaded": true
}
```

Если модель не загружена — `model_loaded: false` (сервер при этом отвечает `200`).

---

## 2. `POST /predict`

Детектирование монет на изображении и расчёт диаметра.

### Параметры запроса

| Параметр | Тип | Где | Обязательный | Описание |
|---|---|---|---|---|
| `file` | binary | form-data | да | Изображение (`jpg/png`) |
| `px_per_mm` | float | form-data | нет | Масштаб px/мм. Если передан — дополнительно считается диаметр в мм |
| `annotate` | bool | query | нет (по умолчанию `false`) | Вернуть PNG с нарисованными bbox и подписями в base64 |

### Пример запроса (Python)

```python
import requests

with open("03_10rubles.jpg", "rb") as f:
    r = requests.post(
        "http://localhost:8000/predict",
        files={"file": ("03_10rubles.jpg", f, "image/jpeg")},
        data={"px_per_mm": 19.487},
        params={"annotate": "true"},
    )
print(r.json())
```

### Пример запроса (cURL)

```bash
curl -X POST "http://localhost:8000/predict?annotate=false" \
  -F "file=@03_10rubles.jpg" \
  -F "px_per_mm=19.487"
```

### Ответ `200 OK`

```json
{
  "coins": [
    {
      "bbox": [120.5, 300.2, 520.7, 700.4],
      "confidence": 0.931,
      "diameter_px": 400.2,
      "diameter_mm": 20.54
    }
  ],
  "count": 1,
  "px_per_mm": 19.487,
  "annotated_image_b64": null
}
```

Поля:
- `bbox` — `[x1, y1, x2, y2]` в пикселях исходного изображения;
- `confidence` — уверенность детектора;
- `diameter_px` — диаметр по bbox: `(w + h) / 2`;
- `diameter_mm` — диаметр в мм (если передан `px_per_mm`, иначе `null`);
- `annotated_image_b64` — PNG в base64 (если `annotate=true`, иначе `null`).

Если монеты не найдены, возвращается `coins: []`, `count: 0`.

### Ошибки

| Код | Причина |
|---|---|
| `400` | Пустой файл, битое изображение, превышен лимит 10 МБ или 4096 px |
| `415` | `content_type` не начинается с `image/` |
| `422` | `px_per_mm <= 0` или ошибка валидации параметров |
| `500` | Ошибка инференса модели (`DetectorError`) |
| `503` | Модель не загружена |

---

## 3. `POST /calibrate`

Калибровка масштаба `px_per_mm` по эталонной монете известного диаметра и пересчёт диаметров всех найденных монет в миллиметры.

В качестве эталона выбирается монета с **максимальной уверенностью** (`confidence`). Для точной калибровки рекомендуется подавать фото с **одной** монетой; при нескольких монетах сервер выдаёт предупреждение в лог.

### Параметры запроса

| Параметр | Тип | Где | Обязательный | Описание |
|---|---|---|---|---|
| `file` | binary | form-data | да | Фото с эталонной монетой |
| `reference_diameter_mm` | float > 0 | form-data | да | Известный диаметр эталонной монеты, мм (например, 20.5 для 1 рубля) |

### Пример запроса (Python)

```python
import requests

with open("calib_single.jpg", "rb") as f:
    r = requests.post(
        "http://localhost:8000/calibrate",
        files={"file": ("calib_single.jpg", f, "image/jpeg")},
        data={"reference_diameter_mm": 20.5},
    )
print(r.json())
```

### Ответ `200 OK`

```json
{
  "px_per_mm": 19.4868,
  "reference_coin": {
    "bbox": [410.1, 512.3, 810.5, 912.9],
    "confidence": 0.942,
    "diameter_px": 400.5,
    "diameter_mm": 20.5
  },
  "coins": [
    {
      "bbox": [410.1, 512.3, 810.5, 912.9],
      "confidence": 0.942,
      "diameter_px": 400.5,
      "diameter_mm": 20.5
    }
  ]
}
```

Поля:
- `px_per_mm` — рассчитанный масштаб (`d_ref_px / reference_diameter_mm`);
- `reference_coin` — монета, выбранная эталоном (с уже пересчитанным `diameter_mm`);
- `coins` — все обнаруженные монеты с диаметрами в мм.

### Ошибки

| Код | Причина |
|---|---|
| `400` / `415` | Некорректный файл или тип |
| `404` | На изображении не найдено ни одной монеты |
| `422` | `reference_diameter_mm <= 0` или невалидный масштаб |
| `500` | Ошибка инференса |
| `503` | Модель не загружена |

---

## Схемы данных (Pydantic)

### `CoinOut`

| Поле | Тип | Описание |
|---|---|---|
| `bbox` | `list[float]` (4) | `[x1, y1, x2, y2]` |
| `confidence` | `float` [0..1] | Уверенность |
| `diameter_px` | `float >= 0` | Диаметр в пикселях |
| `diameter_mm` | `float >= 0 \| null` | Диаметр в мм |

### `PredictResponse`

| Поле | Тип |
|---|---|
| `coins` | `list[CoinOut]` |
| `count` | `int` |
| `px_per_mm` | `float \| null` |
| `annotated_image_b64` | `str \| null` |

### `CalibrateResponse`

| Поле | Тип |
|---|---|
| `px_per_mm` | `float > 0` |
| `reference_coin` | `CoinOut` |
| `coins` | `list[CoinOut]` |

### `HealthResponse`

| Поле | Тип |
|---|---|
| `status` | `str` |
| `model_loaded` | `bool` |

### `ErrorResponse`

```json
{"detail": "Текст ошибки"}
```

---

## Полный сценарий работы через API

1. `GET /health` → убедиться, что `model_loaded: true`.
2. `POST /calibrate` с `calib_single.jpg` и `reference_diameter_mm=20.5` → получить `px_per_mm` (например, `19.487`).
3. `POST /predict` с тестовым фото и `px_per_mm=19.487` (опционально `annotate=true`) → получить список монет с `diameter_mm`.

## Ссылки

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- Исходный код API: `src/api/main.py`
- Схемы: `src/api/schemas.py`