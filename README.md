# Coin Detector — детектирование монет и оценка диаметра

Проект по дисциплине «Технологии ML и искусственного интеллекта»: детектирование монет на изображениях с помощью дообученной модели **YOLO26n** и оценка их диаметра в пикселях и миллиметрах по калибровке эталонной монеты.

## Возможности

- Детектирование монет (класс `coin`) на фото с помощью YOLO26n.
- Расчёт диаметра по ограничивающей рамке: `d_px = (w + h) / 2`.
- Калибровка масштаба `px_per_mm` по эталонной монете известного диаметра (например, 1 руб. = 20.5 мм).
- Перевод диаметра в миллиметры.
- Геометрический фильтр аномальных bbox (вытянутые/гигантские рамки).
- REST API на FastAPI: `/health`, `/predict`, `/calibrate`.
- Веб-интерфейс на Streamlit с режимами «Предсказание» и «Калибровка по эталону».

## Стек

- Python 3.12
- Ultralytics (`yolo26n.pt`), PyTorch 2.11.0+cu128, TorchVision 0.26.0+cu128
- FastAPI + Uvicorn, Pydantic
- Streamlit, Requests, Pillow, NumPy
- Pytest

## Структура проекта

```text
coin-detector/
├── configs/
│   ├── data.yaml
│   └── settings.py
├── data/
│   ├── raw/                  # исходный датасет coins-1apki
│   ├── processed/            # YOLO-формат: images/ + labels/ (train/val/test)
│   └── calibration/          # calib_single.jpg, calib_group.jpg, gt_*.json, test_*/ 
├── models/
│   └── coin_yolo_best.pt     # дообученные веса (не коммитить в git)
├── src/
│   ├── training/
│   │   ├── prepare_data.py
│   │   ├── train.py
│   │   ├── metrics.py
│   │   ├── evaluate.py
│   │   └── calibrated_eval.py
│   ├── inference/
│   │   ├── detector.py
│   │   ├── measurement.py
│   │   └── calibration.py
│   ├── api/
│   │   ├── main.py
│   │   └── schemas.py
│   └── utils/
│       └── io.py
├── frontend/
│   └── app.py
├── tests/
│   ├── test_measurement.py
│   ├── test_calibration.py
│   └── test_metrics.py
├── runs/                     # результаты обучения и оценки (в .gitignore)
├── docs/
│   ├── architecture.md
│   └── api.md
├── requirements.txt
└── README.md