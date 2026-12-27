from PIL import Image, ImageDraw

def draw_boxes(image: Image.Image, coins) -> Image.Image:
    img = image.copy()
    draw = ImageDraw.Draw(img)
    for c in coins:
        x1, y1, x2, y2 = c.bbox
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        label = f"{c.diameter_mm:.1f} mm" if c.diameter_mm else f"{c.diameter_px:.0f} px"
        draw.text((x1, max(y1 - 15, 0)), label, fill="red")
    return img