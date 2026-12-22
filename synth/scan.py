"""Make a digital PDF look like a scan: render each page to a picture, then
add the typical defects of a cheap office scanner (grey tones, a slight tilt,
blur, speckle noise, JPEG compression). The result has no text layer, so the
app must use OCR to read it - exactly what we want to test.
"""
from __future__ import annotations

import io
import random

import pymupdf as fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageFilter

DPI = 200

# How bad the scanner is. "hard" is a tired office copier or a phone photo:
# lower resolution, more tilt and blur, more noise, stronger JPEG compression.
LEVELS = {
    "normal": {"dpi": 200, "angle": 1.2, "blur": (0.3, 0.8), "noise": (4, 10), "quality": (55, 75)},
    "hard": {"dpi": 150, "angle": 2.5, "blur": (0.6, 1.1), "noise": (10, 18), "quality": (30, 50)},
}


def degrade(img: Image.Image, r: random.Random, level: str = "normal") -> Image.Image:
    lv = LEVELS[level]
    img = img.convert("L")
    angle = r.uniform(-lv["angle"], lv["angle"])
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(radius=r.uniform(*lv["blur"])))
    arr = np.asarray(img, dtype=np.float32)
    rng = np.random.default_rng(r.randint(0, 2**32 - 1))
    arr += rng.normal(0, r.uniform(*lv["noise"]), arr.shape)    # sensor noise
    arr = arr * r.uniform(0.9, 1.0) + r.uniform(0, 12)            # slightly grey paper
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_scan(pdf_bytes: bytes, seed: int, level: str = "normal") -> bytes:
    r = random.Random(seed)
    lv = LEVELS[level]
    src = fitz.open(stream=pdf_bytes, filetype="pdf")
    out = fitz.open()
    for page in src:
        pix = page.get_pixmap(dpi=lv["dpi"])
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        buf = io.BytesIO()
        degrade(img, r, level).save(buf, format="JPEG", quality=r.randint(*lv["quality"]))
        new = out.new_page(width=page.rect.width, height=page.rect.height)
        new.insert_image(new.rect, stream=buf.getvalue())
    return out.tobytes(garbage=3, deflate=True)
