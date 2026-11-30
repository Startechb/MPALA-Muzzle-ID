"""
muzzle_preprocess.py  -  Mpala Muzzle project, Week 2
Modular preprocessing for cattle muzzle images:
  * EXIF-safe loading (phone photos are often stored sideways)
  * CLAHE contrast enhancement on the lightness channel only
  * Unsharp-mask sharpening to emphasise the bead / ridge pattern
  * Square letterbox resize (default 300 x 300) without distorting the muzzle
  * A PyTorch transform + Dataset that apply the same steps on the fly

All functions take and return RGB uint8 numpy arrays unless stated otherwise.
"""
import cv2
import numpy as np
from PIL import Image, ImageOps

import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------- loading
def load_rgb(path):
    """Load an image as RGB uint8, applying the EXIF orientation tag."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.array(im.convert("RGB"))


# ---------------------------------------------------------------- enhancement
def apply_clahe(rgb, clip_limit=2.0, tile_grid=(8, 8)):
    """CLAHE on the L channel of LAB, so colours are not shifted.
    clip_limit caps how much local contrast can be boosted (avoids amplifying glare/noise)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def unsharp_mask(rgb, sigma=1.5, amount=1.0, threshold=0):
    """Sharpened = original + amount * (original - blurred).
    threshold > 0 leaves flat low-contrast areas untouched (reduces noise boosting)."""
    img = rgb.astype(np.float32)
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    sharp = img + amount * (img - blurred)
    if threshold > 0:
        low_contrast = np.abs(img - blurred) < threshold
        sharp = np.where(low_contrast, img, sharp)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def weighted_median_sharpen(rgb, ksize=5, amount=1.0):
    """Alternative sharpening using a median blur as the base (more robust to dirt/snot specks)."""
    blurred = cv2.medianBlur(rgb, ksize).astype(np.float32)
    img = rgb.astype(np.float32)
    return np.clip(img + amount * (img - blurred), 0, 255).astype(np.uint8)


def letterbox_square(rgb, size=300, pad_value=0):
    """Resize the longer side to `size` and pad the shorter side, keeping the aspect ratio."""
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def enhance(rgb, clahe_clip=2.0, clahe_tiles=(8, 8), sharpen="unsharp",
            sharpen_sigma=1.5, sharpen_amount=1.0):
    """Full enhancement: CLAHE then sharpening. sharpen in {'unsharp', 'median', None}."""
    out = apply_clahe(rgb, clahe_clip, clahe_tiles)
    if sharpen == "unsharp":
        out = unsharp_mask(out, sharpen_sigma, sharpen_amount)
    elif sharpen == "median":
        out = weighted_median_sharpen(out, amount=sharpen_amount)
    return out


# ---------------------------------------------------------------- ROI cropping
def crop_with_padding(rgb, box_xyxy, pad_frac=0.10):
    """Crop a box (x1, y1, x2, y2) after expanding it by pad_frac of its width/height on each side."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - pad_frac * bw)); y1 = int(max(0, y1 - pad_frac * bh))
    x2 = int(min(w, x2 + pad_frac * bw)); y2 = int(min(h, y2 + pad_frac * bh))
    return rgb[y1:y2, x1:x2]


# ---------------------------------------------------------------- PyTorch pieces
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class MuzzlePreprocess:
    """Callable transform: RGB numpy -> (optional enhancement) -> letterbox -> PIL image.
    Chain it with torchvision augmentations / ToTensor / Normalize."""

    def __init__(self, size=300, do_enhance=True, **enhance_kwargs):
        self.size, self.do_enhance, self.kw = size, do_enhance, enhance_kwargs

    def __call__(self, rgb):
        if self.do_enhance:
            rgb = enhance(rgb, **self.kw)
        return Image.fromarray(letterbox_square(rgb, self.size))


class MuzzleDataset(Dataset):
    """Reads (path, label) pairs. `pre` is a MuzzlePreprocess (or None if crops are already
    enhanced and resized); `tf` is the torchvision transform applied afterwards."""

    def __init__(self, paths, labels, pre=None, tf=None):
        self.paths, self.labels = list(paths), list(labels)
        self.pre, self.tf = pre, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rgb = load_rgb(self.paths[i])
        img = self.pre(rgb) if self.pre is not None else Image.fromarray(rgb)
        if self.tf is not None:
            img = self.tf(img)
        return img, torch.tensor(self.labels[i], dtype=torch.long)
