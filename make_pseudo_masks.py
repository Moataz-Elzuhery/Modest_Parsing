import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

from config import CLASS_NAMES
from utils import colorize_mask

MODEL_ID = "mattmdjaga/segformer_b2_clothes"

# رقم الـ class في الموديل الجاهز  ->  اسم الـ class عندنا (القيمة الافتراضية)
MODEL_TO_OURS = {
    0: "background", 1: "hijab", 2: "hijab", 3: "face",
    4: "abaya", 5: "skirt", 6: "abaya", 7: "abaya", 8: "abaya",
    9: "left_shoe", 10: "right_shoe", 11: "face",
    12: "left_leg", 13: "right_leg", 14: "left_arm", 15: "right_arm",
    16: "bag", 17: "hijab",
}
lookup_table = np.zeros(18, dtype=np.uint8)
for model_id, our_name in MODEL_TO_OURS.items():
    lookup_table[model_id] = CLASS_NAMES.index(our_name)

ID = {name: i for i, name in enumerate(CLASS_NAMES)}

# لو مساحة الحجاب أكبر من مساحة الوش بـ كذا مرة نعتبره خمار طويل (ممكن تغير الرقم)
KHIMAR_AREA_RATIO = 6.0
# الجيبة تفضل جيبة بس لو مساحتها على الأقل كذا من اللبس كله، غير كده بتبقى جزء من العباية
MIN_SKIRT_SHARE = 0.25


def apply_rules(model_ids):
    """بيحوّل ناتج الموديل لـ classes بتاعتنا ويطبق قواعد التصليح."""
    ours = lookup_table[model_ids]

    clothes = np.isin(model_ids, [4, 5, 6, 7, 8])
    skirt = model_ids == 5
    has_top = (model_ids == 4).any()
    keep_skirt = clothes.any() and has_top and skirt.sum() / clothes.sum() >= MIN_SKIRT_SHARE
    if keep_skirt:
        # بلوزة + جيبة: البلوزة تبقى upper_clothes مش عباية
        ours[(model_ids == 4) | (model_ids == 8)] = ID["upper_clothes"]
    else:
        ours[skirt] = ID["abaya"]

    # حجاب كبير جداً قياساً بالوش = خمار
    face_area = (ours == ID["face"]).sum()
    hijab_area = (ours == ID["hijab"]).sum()
    if face_area > 0 and hijab_area / face_area > KHIMAR_AREA_RATIO:
        ours[ours == ID["hijab"]] = ID["khimar"]

    # تنعيم: كل pixel ياخد الـ class الأكتر حواليه (بيشيل البقع الصغيرة)
    smoothed = Image.fromarray(ours).filter(ImageFilter.ModeFilter(size=7))
    return np.array(smoothed)


def print_found_classes(class_id_mask, image_name):
    ids, counts = np.unique(class_id_mask, return_counts=True)
    total = class_id_mask.size
    found = ", ".join(f"{CLASS_NAMES[i]} {100 * c / total:.0f}%" for i, c in zip(ids, counts))
    print(f"  {image_name}: {found}")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="فولدر الصور الخام")
    parser.add_argument("--data", default="data", help="فولدر الخرج")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).to(device).eval()

    data_dir = Path(args.data)
    for sub in ("images", "masks", "color_masks"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

    for image_path in sorted(Path(args.input).iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        image = Image.open(image_path).convert("RGB")
        model_input = processor(images=image, return_tensors="pt").to(device)
        logits = model(**model_input).logits
        logits = F.interpolate(logits, size=image.size[::-1], mode="bilinear", align_corners=False)
        model_ids = logits.argmax(dim=1)[0].cpu().numpy()

        our_ids = apply_rules(model_ids)
        image.save(data_dir / "images" / f"{image_path.stem}.png")
        Image.fromarray(our_ids).save(data_dir / "masks" / f"{image_path.stem}.png")
        Image.fromarray(colorize_mask(our_ids)).save(data_dir / "color_masks" / f"{image_path.stem}.png")
        print_found_classes(our_ids, image_path.name)


if __name__ == "__main__":
    main()
