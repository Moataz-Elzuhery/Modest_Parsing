import argparse
import base64
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from config import CLASS_NAMES, PALETTE, NUM_CLASSES


def mask_to_cvat_rle(binary_mask: np.ndarray) -> str:
    """يحوّل ماسك ثنائي (0/1) لـ RLE مضغوط بـ base64 (CVAT format)."""
    flat = binary_mask.ravel().astype(np.uint8)
    # RLE: متتالية من القيم
    rle = []
    prev = flat[0]
    count = 1
    for val in flat[1:]:
        if val == prev:
            count += 1
        else:
            rle.append(count)
            count = 1
            prev = val
    rle.append(count)
    # لو البداية بـ 1 نضيف 0 في الأول (CVAT يبدأ من 0)
    if flat[0] == 1:
        rle.insert(0, 0)
    rle_bytes = np.array(rle, dtype=np.uint32).tobytes()
    compressed = zlib.compress(rle_bytes)
    return base64.b64encode(compressed).decode("utf-8")


def build_cvat_xml(data_dir: Path) -> str:
    images_dir = data_dir / "color_masks"
    orig_dir = data_dir / "images"

    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<annotations>',
        '  <version>1.1</version>',
        '  <meta>',
        '    <task>',
        '      <labels>',
    ]
    for cid, name in enumerate(CLASS_NAMES):
        r, g, b = PALETTE[cid]
        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        lines.append(f'        <label><name>{name}</name><color>{hex_color}</color><type>mask</type><attributes/></label>')
    lines += ['      </labels>', '    </task>', '  </meta>']

    for mask_path in sorted(images_dir.glob("*.png")):
        stem = mask_path.stem
        color_mask = np.array(Image.open(mask_path).convert("RGB"))
        h, w = color_mask.shape[:2]

        # اسم الصورة الأصلية
        orig_path = orig_dir / f"{stem}.png"
        img_name = orig_path.name if orig_path.exists() else f"{stem}.png"

        lines.append(f'  <image id="{stem}" name="{img_name}" width="{w}" height="{h}">')

        palette_arr = np.array(PALETTE, dtype=np.int32)  # (N, 3)

        for cid, name in enumerate(CLASS_NAMES):
            if cid == 0:  # background نتجاهله
                continue
            r, g, b = PALETTE[cid]
            binary = (
                (color_mask[:, :, 0] == r) &
                (color_mask[:, :, 1] == g) &
                (color_mask[:, :, 2] == b)
            ).astype(np.uint8)

            if binary.sum() == 0:
                continue  # الـ class مش موجود في الصورة دي

            rle_data = mask_to_cvat_rle(binary)
            # Bounding box
            rows = np.any(binary, axis=1)
            cols = np.any(binary, axis=0)
            y1, y2 = np.where(rows)[0][[0, -1]]
            x1, x2 = np.where(cols)[0][[0, -1]]

            lines.append(
                f'    <mask label="{name}" source="auto" occluded="0" '
                f'rle="{rle_data}" '
                f'left="{x1}" top="{y1}" width="{x2 - x1 + 1}" height="{y2 - y1 + 1}" '
                f'z_order="0"><attribute name=""/></mask>'
            )

        lines.append('  </image>')

    lines.append('</annotations>')
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="صدّر الماسكات لـ CVAT XML.")
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", default="cvat_import.xml")
    args = parser.parse_args()

    xml_content = build_cvat_xml(Path(args.data))
    Path(args.output).write_text(xml_content, encoding="utf-8")
    print(f"✅ تم الحفظ في: {args.output}")
    print("   ارفعه في CVAT: Actions → Upload annotations → CVAT 1.1")
