from src.inference.measurement import bbox_to_diameter_px, diameter_px_to_mm

def test_diameter_px():
    assert bbox_to_diameter_px((0, 0, 100, 100)) == 100.0
    assert bbox_to_diameter_px((0, 0, 100, 80)) == 90.0

def test_diameter_to_mm():
    assert diameter_px_to_mm(100, 10) == 10.0