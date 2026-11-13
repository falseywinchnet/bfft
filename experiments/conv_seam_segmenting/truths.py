"""Images with known regions whose boundaries are steps in colour or
luminance over smooth shading (not texture boundaries)."""

from __future__ import annotations

import numpy as np


def _coverage(mask_fn, size: int, ss: int = 4) -> np.ndarray:
    """Area coverage of a shape on a size x size image, from ss x ss subsamples."""
    g = (np.arange(size * ss) + 0.5) / ss
    yy, xx = np.meshgrid(g, g, indexing="ij")
    return mask_fn(xx, yy).reshape(size, ss, size, ss).mean(axis=(1, 3))


def _gradient(size, c0, c1, angle):
    g = (np.arange(size) + 0.5) / size
    yy, xx = np.meshgrid(g, g, indexing="ij")
    t = np.clip(np.cos(angle) * (xx - 0.5) + np.sin(angle) * (yy - 0.5) + 0.5, 0.0, 1.0)
    return np.asarray(c0)[None, None] * (1 - t[..., None]) + np.asarray(c1)[None, None] * t[..., None]


def _blur(image, sigma):
    if sigma <= 0:
        return image
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(image, ((r, r), (r, r), (0, 0)), mode="edge")
    tmp = sum(k[i] * pad[i : i + image.shape[0]] for i in range(2 * r + 1))
    return sum(k[i] * tmp[:, i : i + image.shape[1]] for i in range(2 * r + 1))


def shapes(size: int = 256, *, isoluminant: bool = False, blur: float = 0.0,
           noise: float = 0.0, seed: int = 0):
    """A shaded ground with a shaded disc, a turned rectangle, a triangle and a
    thin bar. Returns (rgb in [0, 1], labels). With `isoluminant` the regions
    differ in hue only."""
    s = float(size)
    def disc(x, y): return (x - 0.30 * s) ** 2 + (y - 0.34 * s) ** 2 < (0.19 * s) ** 2
    def rect(x, y):
        ca, sa = np.cos(0.5), np.sin(0.5)
        u = ca * (x - 0.68 * s) + sa * (y - 0.62 * s)
        v = -sa * (x - 0.68 * s) + ca * (y - 0.62 * s)
        return (np.abs(u) < 0.20 * s) & (np.abs(v) < 0.11 * s)
    def tri(x, y):
        return (y > 0.58 * s) & (y < 0.92 * s) & (x > 0.08 * s + 0.45 * (0.92 * s - y)) & (x < 0.42 * s - 0.45 * (0.92 * s - y))
    def bar(x, y): return (np.abs(x - y - 0.42 * s) < 0.012 * s) & (y < 0.42 * s)
    if isoluminant:
        fills = [((0.55, 0.55, 0.55), (0.55, 0.55, 0.55), 0.0),
                 ((0.78, 0.46, 0.44), (0.76, 0.47, 0.48), 1.0),
                 ((0.36, 0.60, 0.72), (0.38, 0.60, 0.68), 2.0),
                 ((0.45, 0.63, 0.36), (0.48, 0.62, 0.38), 0.3),
                 ((0.70, 0.50, 0.70), (0.70, 0.50, 0.70), 0.0)]
    else:
        fills = [((0.25, 0.27, 0.32), (0.62, 0.60, 0.55), 0.6),
                 ((0.95, 0.80, 0.55), (0.55, 0.30, 0.20), 1.1),
                 ((0.15, 0.35, 0.60), (0.40, 0.70, 0.80), 2.4),
                 ((0.30, 0.55, 0.25), (0.75, 0.85, 0.40), 0.2),
                 ((0.05, 0.05, 0.06), (0.10, 0.10, 0.12), 0.0)]
    image = _gradient(size, *fills[0])
    labels = np.zeros((size, size), dtype=np.int32)
    for index, fn in enumerate((disc, rect, tri, bar), start=1):
        cover = _coverage(fn, size)
        image = image * (1 - cover[..., None]) + _gradient(size, *fills[index]) * cover[..., None]
        labels[cover > 0.5] = index
    image = _blur(image, blur)
    if noise > 0:
        image = image + np.random.default_rng(seed).normal(0.0, noise, image.shape)
    return np.clip(image, 0.0, 1.0), labels


CASES = {
    "shapes": dict(),
    "shapes, noise 0.02": dict(noise=0.02),
    "shapes, noise 0.05": dict(noise=0.05),
    "shapes, blur 1": dict(blur=1.0),
    "shapes, blur 1, noise 0.02": dict(blur=1.0, noise=0.02),
    "same lightness": dict(isoluminant=True),
    "same lightness, noise 0.02": dict(isoluminant=True, noise=0.02),
}
