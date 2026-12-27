from src.inference.calibration import compute_scale

def test_compute_scale():
    scale = compute_scale((0, 0, 205, 205), 20.5)  # 205 px = 20.5 mm
    assert abs(scale - 10.0) < 1e-6