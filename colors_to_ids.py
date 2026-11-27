import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from config import PALETTE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    palette = np.array(PALETTE, dtype=np.int32)

    for mask_path in sorted(Path(args.input).glob("*.png")):
        colored = np.array(Image.open(mask_path).convert("RGB")).astype(np.int32)
        # المسافة بين لون كل pixel وكل لون في الـ palette
        distances = ((colored[:, :, None, :] - palette[None, None]) ** 2).sum(axis=-1)
        class_ids = distances.argmin(axis=-1).astype(np.uint8)   # أقرب لون
        Image.fromarray(class_ids).save(output_dir / mask_path.name)
        print("تم:", mask_path.name)


if __name__ == "__main__":
    main()
