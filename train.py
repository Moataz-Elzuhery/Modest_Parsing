import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation

from config import NUM_CLASSES, CLASS_NAMES, IGNORE_INDEX, IMAGE_SIZE
from utils import normalize_image, update_confusion_matrix, compute_miou


def build_flip_lookup():
    """جدول بيبدل left_ مع right_ . لازم نعمله لأن لما نقلب الصورة أفقياً
    الدراع الشمال بيبقى على يمين الصورة، فلازم اسمه يتبدل برضه."""
    lookup = np.arange(256, dtype=np.uint8)
    for name in CLASS_NAMES:
        if name.startswith("left_"):
            left_id = CLASS_NAMES.index(name)
            right_id = CLASS_NAMES.index("right_" + name[len("left_"):])
            lookup[left_id], lookup[right_id] = right_id, left_id
    return lookup


FLIP_LOOKUP = build_flip_lookup()


class SegmentationDataset(Dataset):
    """بيحمّل صورة + الماسك بتاعها، ولو تدريب بيعمل augmentation بسيط."""

    def __init__(self, data_dir, image_names, is_training):
        self.data_dir = Path(data_dir)
        self.image_names = image_names
        self.is_training = is_training

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):
        name = self.image_names[index]
        image = Image.open(self.data_dir / "images" / f"{name}.png").convert("RGB")
        mask = Image.open(self.data_dir / "masks" / f"{name}.png")
        size = IMAGE_SIZE

        if self.is_training:
            # قلب أفقي، ونبدل أرقام يمين/شمال في الماسك
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
                mask = Image.fromarray(FLIP_LOOKUP[np.array(mask)])
            zoom = random.uniform(0.75, 1.25)   # تكبير/تصغير عشوائي
        else:
            zoom = 1.0

        # نصغّر/نكبّر الصورة والضلع الأطول يبقى حوالي 512 (من غير ما نبوّظ النسبة)
        width, height = image.size
        ratio = size * zoom / max(width, height)
        new_width, new_height = max(1, int(width * ratio)), max(1, int(height * ratio))
        image_array = np.array(image.resize((new_width, new_height), Image.BILINEAR))
        mask_array = np.array(mask.resize((new_width, new_height), Image.NEAREST))  # NEAREST عشان الأرقام متتخلطش

        # لو التكبير خلى الصورة أكبر من 512 نقص منها جزء عشوائي
        if self.is_training:
            top = random.randint(0, max(0, new_height - size))
            left = random.randint(0, max(0, new_width - size))
            image_array = image_array[top:top + size, left:left + size]
            mask_array = mask_array[top:top + size, left:left + size]

        # نحط الصورة جوه مربع 512x512. الحواف الفاضية الماسك فيها 255 (يتجاهلها الموديل)
        canvas_image = np.zeros((size, size, 3), dtype=np.uint8)
        canvas_mask = np.full((size, size), IGNORE_INDEX, dtype=np.uint8)
        crop_height, crop_width = image_array.shape[:2]
        offset_y = random.randint(0, size - crop_height) if self.is_training else 0
        offset_x = random.randint(0, size - crop_width) if self.is_training else 0
        canvas_image[offset_y:offset_y + crop_height, offset_x:offset_x + crop_width] = image_array
        canvas_mask[offset_y:offset_y + crop_height, offset_x:offset_x + crop_width] = mask_array

        if self.is_training:
            # تغيير بسيط في الإضاءة
            brightness = random.uniform(0.8, 1.2)
            shift = random.uniform(-20, 20)
            canvas_image = np.clip(canvas_image.astype(np.float32) * brightness + shift, 0, 255).astype(np.uint8)

        return (torch.from_numpy(normalize_image(canvas_image)),
                torch.from_numpy(canvas_mask.astype(np.int64)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="runs/exp1")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--bs", type=int, default=4, help="batch size")
    parser.add_argument("--lr", type=float, default=6e-5, help="learning rate")
    parser.add_argument("--init", default="mattmdjaga/segformer_b2_clothes",
                        help="الموديل اللي نبدأ منه")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # نقسم الصور: 85% تدريب و15% للتقييم
    all_names = sorted(p.stem for p in (Path(args.data) / "masks").glob("*.png"))
    assert len(all_names) >= 5, "محتاج على الأقل 5 صور بماسكات (والأفضل 300+)"
    random.Random(0).shuffle(all_names)
    num_val = max(1, int(0.15 * len(all_names)))
    val_names, train_names = all_names[:num_val], all_names[num_val:]
    print(f"تدريب: {len(train_names)} صورة | تقييم: {len(val_names)} صورة")

    train_loader = DataLoader(SegmentationDataset(args.data, train_names, True),
                              batch_size=args.bs, shuffle=True, num_workers=2,
                              drop_last=len(train_names) > args.bs)
    val_loader = DataLoader(SegmentationDataset(args.data, val_names, False),
                            batch_size=args.bs, num_workers=2)

    model = SegformerForSemanticSegmentation.from_pretrained(
        args.init, num_labels=NUM_CLASSES, ignore_mismatched_sizes=True,
        id2label=dict(enumerate(CLASS_NAMES)),
        label2id={name: i for i, name in enumerate(CLASS_NAMES)},
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader))
    grad_scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")  # للـ mixed precision

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_miou = -1.0

    for epoch in range(args.epochs):          # epoch = لفة كاملة على كل صور التدريب
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                # لما نديله labels بيحسب الـ loss لوحده (CrossEntropy ويتجاهل 255)
                loss = model(pixel_values=images, labels=labels).loss
            optimizer.zero_grad(set_to_none=True)
            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()
            scheduler.step()
            total_loss += loss.item()

        # تقييم على صور مشافهاش في التدريب
        model.eval()
        confusion_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        with torch.no_grad():
            for images, labels in val_loader:
                logits = model(pixel_values=images.to(device)).logits
                logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
                predicted = logits.argmax(dim=1).cpu().numpy()
                update_confusion_matrix(confusion_matrix, predicted, labels.numpy())
        mean_iou, iou_per_class = compute_miou(confusion_matrix)

        print(f"epoch {epoch + 1}/{args.epochs} | loss {total_loss / len(train_loader):.4f} | val mIoU {mean_iou:.4f}")
        if mean_iou > best_miou:               # نحفظ أحسن نسخة بس
            best_miou = mean_iou
            model.save_pretrained(output_dir / "best")
            per_class = ", ".join(f"{n}:{v:.2f}" for n, v in zip(CLASS_NAMES, iou_per_class) if not np.isnan(v))
            print("  تم حفظ أحسن موديل |", per_class)


if __name__ == "__main__":
    main()
