import numpy as np
from PIL import Image
from config import PALETTE, NUM_CLASSES

# القيم دي هي المتوسط والانحراف اللي الموديل اتدرب بيهم (ImageNet)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def colorize_mask(class_id_mask):
    """بياخد ماسك أرقام (كل pixel = رقم class) ويرجعه صورة ملونة نقدر نشوفها."""
    height, width = class_id_mask.shape
    colored = np.zeros((height, width, 3), dtype=np.uint8)
    for class_id, color in enumerate(PALETTE):
        colored[class_id_mask == class_id] = color
    return colored


def blend_overlay(image, colored_mask, alpha=0.5):
    """بيركّب الماسك الملون فوق الصورة الأصلية بشفافية (ده الـ overlay)."""
    image_array = np.array(image.convert("RGB")).astype(np.float32)
    is_foreground = (colored_mask.sum(axis=2) > 0)[..., None]   # أي مكان مش أسود
    blended = np.where(is_foreground,
                       image_array * (1 - alpha) + colored_mask * alpha,
                       image_array)
    return Image.fromarray(blended.astype(np.uint8))


def normalize_image(image_array):
    """يحول الصورة (H,W,3) بقيم 0-255 للشكل اللي الموديل بيفهمه (3,H,W) مظبوط الأرقام."""
    scaled = image_array.astype(np.float32) / 255.0
    normalized = (scaled - IMAGENET_MEAN) / IMAGENET_STD
    return normalized.transpose(2, 0, 1)   # القنوات الأول


def update_confusion_matrix(confusion_matrix, predicted, ground_truth, ignore_index=255):
    """بيزود في مصفوفة الخلط: كام pixel كان حقيقته class كذا والموديل قال class كذا."""
    valid = ground_truth != ignore_index
    flat_index = NUM_CLASSES * ground_truth[valid].astype(int) + predicted[valid].astype(int)
    counts = np.bincount(flat_index, minlength=NUM_CLASSES ** 2)
    confusion_matrix += counts.reshape(NUM_CLASSES, NUM_CLASSES)
    return confusion_matrix


def compute_miou(confusion_matrix):
    """بيحسب IoU لكل class ومتوسطهم (mIoU). IoU = التقاطع ÷ الاتحاد."""
    intersection = np.diag(confusion_matrix).astype(np.float64)
    union = confusion_matrix.sum(axis=0) + confusion_matrix.sum(axis=1) - np.diag(confusion_matrix)
    iou_per_class = np.where(union > 0, intersection / np.maximum(union, 1), np.nan)
    return float(np.nanmean(iou_per_class)), iou_per_class
