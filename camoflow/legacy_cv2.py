"""Small OpenCV compatibility layer for the historical image operations."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageColor, ImageFilter
from scipy import ndimage

IMREAD_COLOR = 1
IMREAD_GRAYSCALE = 0
INTER_NEAREST = 0
INTER_LINEAR = 1
INTER_AREA = 3
BORDER_REPLICATE = 1
COLOR_BGR2RGB = 4
COLOR_RGB2BGR = 4
COLOR_RGB2GRAY = 7
COLOR_RGB2LAB = 57
CV_32F = np.float32
CC_STAT_AREA = 4


def imread(path, flags=IMREAD_COLOR):
    try:
        image = Image.open(path)
    except Exception:
        return None
    if flags == IMREAD_GRAYSCALE:
        return np.asarray(image.convert("L"))
    return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()


def imwrite(path, image):
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = arr[:, :, ::-1]
    Image.fromarray(np.asarray(arr).astype(np.uint8)).save(path)
    return True


def cvtColor(image, code):
    arr = np.asarray(image)
    if code in (COLOR_BGR2RGB, COLOR_RGB2BGR):
        return arr[:, :, ::-1].copy()
    if code == COLOR_RGB2GRAY:
        return np.asarray(Image.fromarray(arr.astype(np.uint8)).convert("L"))
    if code == COLOR_RGB2LAB:
        # LAB is only used in legacy diagnostics. Keep a deterministic 3-channel
        # representation when the optional native OpenCV package is unavailable.
        return arr.copy()
    raise ValueError(f"unsupported color conversion {code}")


def resize(image, dsize, interpolation=INTER_LINEAR):
    arr = np.asarray(image)
    width, height = int(dsize[0]), int(dsize[1])
    src_h, src_w = arr.shape[:2]
    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8)
    if interpolation == INTER_NEAREST:
        ys = np.minimum(
            ((np.arange(height) + 0.5) * src_h / height).astype(np.int64), src_h - 1
        )
        xs = np.minimum(
            ((np.arange(width) + 0.5) * src_w / width).astype(np.int64), src_w - 1
        )
        return arr[ys[:, None], xs[None, :]].copy()
    if interpolation not in (INTER_LINEAR, INTER_AREA):
        raise ValueError(f"unsupported interpolation {interpolation}")
    # OpenCV INTER_LINEAR uses half-pixel coordinates and edge replication.
    fy = (np.arange(height, dtype=np.float64) + 0.5) * src_h / height - 0.5
    fx = (np.arange(width, dtype=np.float64) + 0.5) * src_w / width - 0.5
    y0 = np.floor(fy).astype(np.int64)
    x0 = np.floor(fx).astype(np.int64)
    ay = fy - y0
    ax = fx - x0
    y0 = np.clip(y0, 0, src_h - 1)
    x0 = np.clip(x0, 0, src_w - 1)
    y1 = np.clip(y0 + 1, 0, src_h - 1)
    x1 = np.clip(x0 + 1, 0, src_w - 1)
    # Clamp the fractional part at replicated borders, matching OpenCV.
    ay[fy < 0] = 0
    ay[fy >= src_h - 1] = 0
    ax[fx < 0] = 0
    ax[fx >= src_w - 1] = 0
    work = arr.astype(np.float64, copy=False)
    if arr.ndim == 3:
        top = (
            work[y0[:, None], x0[None, :]] * (1 - ax)[None, :, None]
            + work[y0[:, None], x1[None, :]] * ax[None, :, None]
        )
        bottom = (
            work[y1[:, None], x0[None, :]] * (1 - ax)[None, :, None]
            + work[y1[:, None], x1[None, :]] * ax[None, :, None]
        )
        out = top * (1 - ay)[:, None, None] + bottom * ay[:, None, None]
    else:
        top = (
            work[y0[:, None], x0[None, :]] * (1 - ax)[None, :]
            + work[y0[:, None], x1[None, :]] * ax[None, :]
        )
        bottom = (
            work[y1[:, None], x0[None, :]] * (1 - ax)[None, :]
            + work[y1[:, None], x1[None, :]] * ax[None, :]
        )
        out = top * (1 - ay)[:, None] + bottom * ay[:, None]
    if np.issubdtype(arr.dtype, np.integer):
        out = np.clip(np.rint(out), np.iinfo(arr.dtype).min, np.iinfo(arr.dtype).max)
    return out.astype(arr.dtype)


def connectedComponentsWithStats(image, connectivity=8):
    labels, n = ndimage.label(np.asarray(image).astype(bool))
    stats = np.zeros((n + 1, 5), dtype=np.int32)
    centroids = np.zeros((n + 1, 2), dtype=np.float64)
    for label in range(1, n + 1):
        yy, xx = np.where(labels == label)
        stats[label] = [
            xx.min(),
            yy.min(),
            xx.max() - xx.min() + 1,
            yy.max() - yy.min() + 1,
            len(xx),
        ]
        centroids[label] = [xx.mean(), yy.mean()]
    return n + 1, labels.astype(np.int32), stats, centroids


def Sobel(gray, ddepth, dx, dy, ksize=3):
    return ndimage.sobel(
        np.asarray(gray, dtype=np.float32), axis=1 if dx else 0, mode="nearest"
    )


def Laplacian(gray, ddepth):
    return ndimage.laplace(np.asarray(gray, dtype=np.float32), mode="nearest")


def blur(image, ksize):
    sigma = max(float(ksize[0]), float(ksize[1])) / 3.0
    return ndimage.gaussian_filter(np.asarray(image), sigma=sigma, mode="nearest")
