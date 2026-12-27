from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "coin_yolo_best.pt"
DATA_YAML = ROOT / "configs" / "data.yaml"
CALIBRATION_DIR = ROOT / "data" / "calibration"

IMG_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

# Диаметры эталонных монет РФ, мм (для калибровки)
REFERENCE_COINS_MM = {
    "1_ruble": 20.5,
    "2_rubles": 23.0,
    "5_rubles": 25.0,
    "10_rubles": 22.0,
}