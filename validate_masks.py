import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from config import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES


def validate_masks(data_dir: Path) -> bool:
    images_dir = data_dir / "images"
    masks_dir = data_dir / "masks"

    image_stems = {p.stem for p in images_dir.glob("*.png")}
    mask_stems = {p.stem for p in masks_dir.glob("*.png")}

    errors = []
    warnings_list = []
    class_pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    for stem in sorted(image_stems - mask_stems):
        warnings_list.append(f"صورة بدون ماسك: {stem}.png")
    for stem in sorted(mask_stems - image_stems):
        warnings_list.append(f"ماسك بدون صورة: {stem}.png")

    for mask_path in sorted(masks_dir.glob("*.png")):
        stem = mask_path.stem
        mask = np.array(Image.open(mask_path))

        if stem in image_stems:
            img_size = Image.open(images_dir / f"{stem}.png").size
            msk_size = Image.open(mask_path).size
            if img_size != msk_size:
                errors.append(f"حجم مختلف [{stem}]: صورة {img_size} ≠ ماسك {msk_size}")

        valid_values = set(range(NUM_CLASSES)) | {IGNORE_INDEX}
        invalid = ~np.isin(mask, list(valid_values))
        if invalid.any():
            bad = np.unique(mask[invalid])
            errors.append(f"قيم غير صالحة في {stem}.png: {bad}")

        foreground = (mask > 0) & (mask != IGNORE_INDEX)
        fg_ratio = foreground.sum() / mask.size
        if fg_ratio < 0.01:
            warnings_list.append(f"ماسك شبه فاضية ({fg_ratio:.1%} foreground): {stem}.png")

        for cid in range(NUM_CLASSES):
            class_pixel_counts[cid] += (mask == cid).sum()

    print("\n" + "=" * 60)
    print(f"فولدر: {data_dir}")
    print(f" صور: {len(image_stems)} | ماسكات: {len(mask_stems)}")
    print("=" * 60)

    if errors:
        print(f"\nأخطاء ({len(errors)}):")
        for e in errors:
            print(f"{e}")
    else:
        print("\nلا أخطاء!")

    if warnings_list:
        print(f"\n تحذيرات ({len(warnings_list)}):")
        for w in warnings_list:
            print(f"{w}")

    total = class_pixel_counts.sum()
    print("\n توزيع الـ Classes:")
    print(f"   {'ID':>3}  {'Class':<16}  {'Pixels':>10}  {'%':>6}")
    print(f"   {'-'*3}  {'-'*16}  {'-'*10}  {'-'*6}")
    for cid, name in enumerate(CLASS_NAMES):
        cnt = class_pixel_counts[cid]
        pct = 100 * cnt / max(total, 1)
        flag = "  نادر جداً" if 0 < cnt < 1000 else ""
        print(f"   {cid:>3}  {name:<16}  {cnt:>10,}  {pct:>5.1f}%{flag}")

    zero_cls = [CLASS_NAMES[i] for i in range(NUM_CLASSES) if class_pixel_counts[i] == 0]
    if zero_cls:
        print(f"\n Classes غير موجودة بعد: {', '.join(zero_cls)}")

    print("=" * 60)
    is_ok = len(errors) == 0
    print(f"{' الداتا جاهزة للتدريب!' if is_ok else ' صلّح الأخطاء الأول.'}\n")
    return is_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    validate_masks(Path(args.data))
