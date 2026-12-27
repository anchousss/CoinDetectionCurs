from src.inference.measurement import bbox_to_diameter_px

def compute_scale(reference_bbox, reference_diameter_mm: float) -> float:
    """px_per_mm по эталонной монете известного диаметра."""
    d_px = bbox_to_diameter_px(reference_bbox)
    return d_px / reference_diameter_mm