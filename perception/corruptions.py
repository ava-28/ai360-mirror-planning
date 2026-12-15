import numpy as np
from PIL import Image, ImageFilter

# Image corruptions for the uncertainty audit and U1. img is a float array (H, W, 3) in [0, 1].
#   noise_s     additive Gaussian noise, std s (seeded, so the same image gets the same noise)
#   blur_r      Gaussian blur, radius r pixels
#   bright_f    pixel values times f
#   contrast_f  (x - image mean) * f + image mean


def corrupt(img, cond, seed):
    if cond == "clean":
        return img
    kind, value = cond.split("_")
    v = float(value)
    if kind == "noise":
        return np.clip(img + v * np.random.default_rng(seed).standard_normal(img.shape), 0, 1)
    if kind == "blur":
        pil = Image.fromarray((img * 255).round().astype(np.uint8)).filter(ImageFilter.GaussianBlur(v))
        return np.asarray(pil, dtype=np.float32) / 255
    if kind == "bright":
        return np.clip(img * v, 0, 1)
    if kind == "contrast":
        return np.clip((img - img.mean()) * v + img.mean(), 0, 1)
    raise ValueError(cond)
