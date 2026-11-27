from PIL import Image, ImageDraw, ImageFont
from config import CLASSES

cols, cell_w, cell_h = 4, 330, 70
rows = (len(CLASSES) + cols - 1) // cols
img = Image.new("RGB", (cols * cell_w, rows * cell_h + 20), "white")
draw = ImageDraw.Draw(img)
try:
    font = ImageFont.truetype("arial.ttf", 26)
except OSError:
    font = ImageFont.load_default()
for i, (name, color) in enumerate(CLASSES):
    x, y = (i % cols) * cell_w + 20, (i // cols) * cell_h + 15
    draw.rounded_rectangle([x, y, x + 60, y + 40], 8, fill=color, outline=(120, 120, 120), width=2)
    draw.text((x + 75, y + 6), f"{i} {name}", fill="black", font=font)
img.save("legend.png")
print("saved legend.png")
