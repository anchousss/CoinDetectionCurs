"""Дообучение YOLO на одном классе 'coin'."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ultralytics import YOLO

from configs.settings import DATA_YAML, IMG_SIZE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train YOLO on coin dataset")
    p.add_argument("--model", default="yolo26n.pt", help="Предобученные веса")
    p.add_argument("--data", type=Path, default=DATA_YAML)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=IMG_SIZE)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=20, help="Early stopping")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None, help="'0' для GPU, 'cpu' для CPU")
    p.add_argument("--project", default="runs/train")
    p.add_argument("--name", default="coin_yolo")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cos-lr", action="store_true", help="Косинусный LR-шедулер")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"Не найден конфиг датасета: {args.data}. "
            f"Сначала запустите prepare_data.py."
        )
    try:
        model = YOLO(args.model)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"Не удалось загрузить модель '{args.model}': {exc}. "
            f"Попробуйте --model yolo11n.pt или --model yolov8n.pt."
        ) from exc

    logger.info("Старт обучения: model=%s, data=%s", args.model, args.data)

    train_kwargs = dict(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        project=args.project,
        name=args.name,
        seed=args.seed,
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        cos_lr=args.cos_lr,
        # Сохранять лучшие веса по val — Ultralytics делает это сам
        save=True,
        plots=True,
        verbose=True,
    )
    if args.device is not None:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)

    # Копируем лучшие веса в models/
    best_src = Path(results.save_dir) / "weights" / "best.pt"
    if best_src.exists():
        dst = Path("models")
        dst.mkdir(parents=True, exist_ok=True)
        out = dst / f"{args.name}_best.pt"
        out.write_bytes(best_src.read_bytes())
        logger.info("Лучшие веса сохранены: %s", out)
    else:
        logger.warning("best.pt не найден в %s", results.save_dir)

    logger.info("Обучение завершено. Артефакты: %s", results.save_dir)


if __name__ == "__main__":
    main()