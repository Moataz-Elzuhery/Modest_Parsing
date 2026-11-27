from pathlib import Path
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerForSemanticSegmentation

from config import IMAGE_SIZE
from utils import normalize_image, colorize_mask, blend_overlay


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SegformerForSemanticSegmentation.from_pretrained(args.model).to(device).eval()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    size = IMAGE_SIZE

    for image_path in sorted(Path(args.input).iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        # نصغّر الصورة (من غير ما نبوّظ النسبة) ونحطها في مربع 512x512
        ratio = size / max(width, height)
        new_width, new_height = max(1, int(width * ratio)), max(1, int(height * ratio))
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[:new_height, :new_width] = np.array(image.resize((new_width, new_height), Image.BILINEAR))

        model_input = torch.from_numpy(normalize_image(canvas))[None].to(device)
        logits = model(pixel_values=model_input).logits
        logits = F.interpolate(logits, size=(size, size), mode="bilinear", align_corners=False)
        logits = logits[:, :, :new_height, :new_width]            # نشيل الحواف الفاضية
        logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        class_ids = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

        colored_mask = colorize_mask(class_ids)
        overlay = blend_overlay(image, colored_mask)

        result = Image.new("RGB", (width * 3, height))
        result.paste(image, (0, 0))
        result.paste(Image.fromarray(colored_mask), (width, 0))
        result.paste(overlay, (2 * width, 0))
        result.save(output_dir / f"{image_path.stem}_result.png")
        print("تم:", image_path.name)


if __name__ == "__main__":
    main()
