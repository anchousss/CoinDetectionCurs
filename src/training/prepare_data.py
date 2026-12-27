"""Подготовка датасета coins-1apki под один класс 'coin'.

Читает data/raw/coins-1apki, оставляет только объекты класса 'coin',
переиндексирует их в класс 0 и сохраняет в data/processed в формате YOLO.
"""
from __future__ import annotations

import argparse
import logging
import shutil
from collections import Counter
from pathlib import Path

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("prepare_data")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Соответствие папок исходного датасета и наших
SPLIT_MAP = {
    "train": "train",
    "valid": "val",
    "val": "val",
    "test": "test",
}


def load_names(data_yaml: Path) -> dict[int, str]:
    """Возвращает {class_id: class_name} из data.yaml."""
    with data_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names = cfg.get("names")
    if isinstance(names, list):
        return {i: str(name) for i, name in enumerate(names)}
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    raise ValueError(f"Не удалось прочитать names из {data_yaml}")


def find_coin_id(names: dict[int, str], target: str = "coin") -> int:
    for cid, name in names.items():
        if name.strip().lower() == target.lower():
            return cid
    raise ValueError(
        f"Класс '{target}' не найден в data.yaml. Доступные: {names}"
    )


def process_split(
    src_split_dir: Path,
    dst_images_dir: Path,
    dst_labels_dir: Path,
    coin_id: int,
    strict: bool,
) -> Counter:
    """Обрабатывает одну выборку (train/valid/test)."""
    stats = Counter()
    img_dir = src_split_dir / "images"
    lbl_dir = src_split_dir / "labels"

    if not img_dir.exists():
        logger.warning("Нет папки с изображениями: %s", img_dir)
        return stats

    dst_images_dir.mkdir(parents=True, exist_ok=True)
    dst_labels_dir.mkdir(parents=True, exist_ok=True)

    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        stats["total_images"] += 1

        label_path = lbl_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            stats["no_label"] += 1
            continue

        kept_lines: list[str] = []
        has_coin = False
        has_other = False

        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                cls_id = int(float(parts[0]))
            except ValueError:
                continue
            if cls_id == coin_id:
                has_coin = True
                # переиндексация в класс 0
                kept_lines.append("0 " + " ".join(parts[1:]))
            else:
                has_other = True

        if not has_coin:
            stats["skipped_no_coin"] += 1
            continue

        if strict and has_other:
            stats["skipped_mixed_strict"] += 1
            continue

        if has_other:
            stats["mixed_images_kept"] += 1
        else:
            stats["pure_coin_images"] += 1

        # сохраняем
        shutil.copy2(img_path, dst_images_dir / img_path.name)
        (dst_labels_dir / f"{img_path.stem}.txt").write_text(
            "\n".join(kept_lines) + "\n", encoding="utf-8"
        )
        stats["saved_images"] += 1
        stats["saved_coins"] += len(kept_lines)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("data/raw/coins-1apki"),
        help="Папка со скачанным датасетом coins-1apki",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("data/processed"),
        help="Куда сохранить отфильтрованный датасет",
    )
    parser.add_argument(
        "--yaml-out",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Куда записать итоговый data.yaml",
    )
    parser.add_argument(
        "--class-name",
        default="coin",
        help="Имя целевого класса",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Оставлять только изображения без других классов",
    )
    args = parser.parse_args()

    src_yaml = args.src / "data.yaml"
    if not src_yaml.exists():
        raise FileNotFoundError(f"Не найден {src_yaml}")

    names = load_names(src_yaml)
    coin_id = find_coin_id(names, args.class_name)
    logger.info("Исходные классы: %s", names)
    logger.info("Целевой класс '%s' имеет id=%d", args.class_name, coin_id)

    if args.dst.exists():
        logger.info("Очищаю существующую папку %s", args.dst)
        shutil.rmtree(args.dst)
    args.dst.mkdir(parents=True, exist_ok=True)

    total_stats: dict[str, Counter] = {}
    for src_name, dst_name in SPLIT_MAP.items():
        src_split = args.src / src_name
        if not src_split.exists():
            continue
        dst_images = args.dst / "images" / dst_name
        dst_labels = args.dst / "labels" / dst_name
        stats = process_split(
            src_split, dst_images, dst_labels, coin_id, args.strict
        )
        total_stats[dst_name] = stats
        logger.info(
            "Сплит %s: images=%d, saved=%d, coins=%d, no_coin=%d, mixed_kept=%d",
            dst_name,
            stats["total_images"],
            stats["saved_images"],
            stats["saved_coins"],
            stats["skipped_no_coin"],
            stats["mixed_images_kept"],
        )

    # Итоговый data.yaml под наш проект
    out_yaml = {
        "path": str(args.dst.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: args.class_name},
    }
    args.yaml_out.parent.mkdir(parents=True, exist_ok=True)
    with args.yaml_out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(out_yaml, f, allow_unicode=True, sort_keys=False)

    logger.info("Готово. Конфиг сохранён в %s", args.yaml_out)
    logger.info("Итог: %s", total_stats)


if __name__ == "__main__":
    main()
