"""Carga de fotos etiquetadas y recortes aleatorios para entrenar.

Cada grupo es una carpeta con `fotos/*.jpg` y `etiquetas/*.png`, con el mismo nombre.
En la etiqueta, 0 es tierra, 254 agua, 255 dudoso (no cuenta) y los valores
intermedios, probabilidad.
"""
import glob
import os

import cv2
import numpy as np

IGNORE = 255


def load_group(folder):
    items = []
    for path in sorted(glob.glob(os.path.join(folder, 'etiquetas', '*.png'))):
        photo = os.path.join(folder, 'fotos', os.path.splitext(os.path.basename(path))[0] + '.jpg')
        label = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        image = cv2.imread(photo)
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if label.shape != image.shape[:2]:
            label = cv2.resize(label, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        items.append({1: (image, label)})
    return items


def reduced(item, factor):
    """Copia reducida. La etiqueta se promedia para no perder los pasos estrechos."""
    if factor not in item:
        image, label = item[1]
        size = (label.shape[1] // factor, label.shape[0] // factor)
        valid = (label != IGNORE).astype(np.float32)
        total = cv2.resize(label * valid, size, interpolation=cv2.INTER_AREA)
        share = cv2.resize(valid, size, interpolation=cv2.INTER_AREA)
        mean = np.minimum(254, total / np.maximum(share, 1e-6))
        item[factor] = (
            cv2.resize(image, size, interpolation=cv2.INTER_AREA),
            np.where(share > 0.6, mean, IGNORE).astype(np.uint8),
        )
    return item[factor]


def jitter(x, rng):
    """Cambios de luz, color, bruma, desenfoque, ruido y compresión."""
    x = x.astype(np.float32) / 255
    if rng.random() < 0.8:
        x = x ** rng.uniform(0.6, 1.6)
    if rng.random() < 0.8:
        x = (x - x.mean()) * rng.uniform(0.65, 1.4) + x.mean() * rng.uniform(0.6, 1.35)
    if rng.random() < 0.7:
        x = x * np.array([rng.uniform(0.85, 1.15) for _ in range(3)], np.float32)
    if rng.random() < 0.6:
        gray = (x @ np.array([0.3, 0.59, 0.11], np.float32))[..., None]
        x = gray + (x - gray) * rng.uniform(0.3, 1.6)
    if rng.random() < 0.15:
        x = x * rng.uniform(0.6, 0.9) + rng.uniform(0.05, 0.3)
    x = np.clip(x, 0, 1)
    if rng.random() < 0.25:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.4))
    if rng.random() < 0.25:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0.005, 0.03), x.shape)
        x = np.clip(x + noise.astype(np.float32), 0, 1)
    x = (x * 255).astype(np.uint8)
    if rng.random() < 0.35:
        x = cv2.imdecode(cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 90)])[1], 1)
    return x


def random_crop(item, size, rng, scales, nadir):
    """Recorte girado, volteado y escalado. `nadir`: visto desde arriba, así que vale cualquier giro."""
    height, width = item[1][1].shape
    scale = np.exp(rng.uniform(*np.log(scales)))
    scale = max(scale, size * 0.55 / min(height, width))
    stretch = np.exp(rng.uniform(-0.2, 0.2)) if rng.random() < 0.5 else 1.0
    sx, sy = scale * stretch, scale / stretch
    if nadir:
        angle = rng.uniform(-180, 180) if rng.random() < 0.6 else rng.choice([0, 90, 180, 270])
    else:
        angle = rng.uniform(-12, 12)
    flip = -1 if rng.random() < 0.5 else 1
    cos, sin = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    a, b, c, d = cos * flip / sx, -sin / sy, sin * flip / sx, cos / sy
    margin = size / 2 / scale * 0.7
    cx = rng.uniform(min(margin, width / 2), max(width - margin, width / 2))
    cy = rng.uniform(min(margin, height / 2), max(height - margin, height / 2))
    factor = 1 if scale >= 0.6 else 2 if scale >= 0.3 else 4
    image, label = reduced(item, factor)
    matrix = np.array([[a, b, cx - (a + b) * size / 2], [c, d, cy - (c + d) * size / 2]]) / factor
    x = cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)
    y = cv2.warpAffine(label, matrix, (size, size), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
    return jitter(x, rng), y
