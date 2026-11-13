"""Evidence for a boundary on every edge of the pixel grid, from CONV lines.

An image is three height fields (OKLab L, a, b). Every row and every column
is a CONV line through its pixels. For the edge between two neighbouring
pixels the line through them gives:

``deficit``   what the admission clipped in the two cells beside the edge. On
              smooth data nothing is clipped; beside a step the unconstrained
              quintic would ring and the admission removes that.
``jump``      how far each pixel is from the other side's one-sided jet carried
              across the edge (the smaller of the two): the height of the step
              the two sides disagree about.
``relief``    the deficit beside the edge that goes away when the edge is cut.
``rough``     the second differences on the two sides: how unsmooth each side
              is by itself (texture and noise).

Each is per channel; `strength` combines the channels as a colour difference.
"""

from __future__ import annotations

import numpy as np

from . import conv_line


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                   [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    lms = np.cbrt(linear @ m1.T)
    return lms @ m2.T


def _one_sided_jump(y: np.ndarray, order: int) -> np.ndarray:
    """Per edge: min over the two sides of |other pixel - this side carried across|.

    order 0: the side's last value; 1: its last value and slope; 2: with its
    curvature (the one-sided three-sample jet).
    """
    n = y.shape[-1]
    pad = np.concatenate([y[..., :1]] * 2 + [y] + [y[..., -1:]] * 2, axis=-1)
    c = lambda k: pad[..., 2 + k : 2 + k + n]
    if order == 0:
        from_left = c(0)
        from_right = c(0)
    elif order == 1:
        from_left = 2.0 * c(0) - c(-1)
        from_right = 2.0 * c(0) - c(1)
    else:
        from_left = 3.0 * c(0) - 3.0 * c(-1) + c(-2)
        from_right = 3.0 * c(0) - 3.0 * c(1) + c(2)
    left_miss = y[..., 1:] - from_left[..., :-1]     # right pixel against the left side
    right_miss = from_right[..., 1:] - y[..., :-1]   # left pixel against the right side
    agree = np.sign(left_miss) == np.sign(right_miss)
    return np.where(agree, np.minimum(np.abs(left_miss), np.abs(right_miss)), 0.0)


def line_evidence(y: np.ndarray) -> dict:
    """Evidence on the N-1 edges of every line of `y` (lines along the last axis)."""
    y = np.asarray(y, dtype=np.float64)
    n = y.shape[-1]
    a, c = conv_line.admit(y)
    cell_deficit = np.abs(a - c).sum(axis=-1)
    padded = np.concatenate([np.zeros_like(cell_deficit[..., :1]), cell_deficit,
                             np.zeros_like(cell_deficit[..., :1])], axis=-1)
    deficit = padded[..., :-2] + padded[..., 2:]          # the cells beside each edge
    second = np.zeros_like(y)
    second[..., 1:-1] = np.abs(y[..., 2:] - 2.0 * y[..., 1:-1] + y[..., :-2])
    # each side's own roughness, taken one sample away from the edge so that the step is not in it
    left_rough = np.concatenate([second[..., :1], second[..., :-2]], axis=-1)
    right_rough = np.concatenate([second[..., 2:], second[..., -1:]], axis=-1)
    return {
        "difference": np.abs(np.diff(y, axis=-1)),
        "deficit": deficit,
        "jump1": _one_sided_jump(y, 1),
        "jump2": _one_sided_jump(y, 2),
        "rough": np.maximum(left_rough, right_rough),
    }


def relief(y: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Per edge: the deficit beside it without the cuts, less the deficit with them."""
    a, c = conv_line.admit(y)
    before = np.abs(a - c).sum(axis=-1)
    a2, c2 = conv_line.admit(y, cuts)
    after = np.where(cuts, 0.0, np.abs(a2 - c2).sum(axis=-1))
    def beside(d):
        p = np.concatenate([np.zeros_like(d[..., :1]), d, np.zeros_like(d[..., :1])], axis=-1)
        return p[..., :-2] + p[..., 2:]
    return beside(before) - beside(after)


def image_evidence(rgb: np.ndarray) -> dict:
    """For an HxWx3 image: each kind of evidence on the horizontal edges
    (H, W-1) and the vertical edges (H-1, W), the three channels combined as a
    Euclidean length in OKLab."""
    lab = srgb_to_oklab(rgb)
    rows = line_evidence(np.moveaxis(lab, 2, 0))                     # (3, H, W-1)
    columns = line_evidence(np.moveaxis(lab, 2, 0).swapaxes(1, 2))   # (3, W, H-1)
    out = {"lab": lab}
    for key in rows:
        out[key] = (np.sqrt((rows[key] ** 2).sum(axis=0)),
                    np.sqrt((columns[key] ** 2).sum(axis=0)).T)
    return out


# ---- evidence at a scale ---------------------------------------------------

def _prefix(y):
    return np.concatenate([np.zeros_like(y[..., :1]), np.cumsum(y, axis=-1)], axis=-1)


def _block(y, lo, hi):
    """The mean of y[x+lo .. x+hi] for the edge between x and x+1 (clamped at the ends)."""
    n = y.shape[-1]
    c = _prefix(y)
    x = np.arange(n - 1)
    a = np.clip(x + lo, 0, n - 1)
    b = np.clip(x + hi, 0, n - 1)
    return (c[..., b + 1] - c[..., a]) / (b - a + 1)


def block_step(y: np.ndarray, scale: int, one_sided: bool = False) -> np.ndarray:
    """Per edge, signed: the mean of the `scale` samples right of it less the
    mean of those left of it. With `one_sided`, each side's block and the
    block behind it carry a line across the edge first (the side's one-sided
    jet on block means), and the smaller of the two misses is kept."""
    left = _block(y, -scale + 1, 0)
    right = _block(y, 1, scale)
    if not one_sided:
        return right - left
    left_behind = _block(y, -2 * scale + 1, -scale)
    right_behind = _block(y, scale + 1, 2 * scale)
    left_miss = right - (2.0 * left - left_behind)
    right_miss = (2.0 * right - right_behind) - left
    agree = np.sign(left_miss) == np.sign(right_miss)
    return np.where(agree, np.sign(left_miss) * np.minimum(np.abs(left_miss), np.abs(right_miss)), 0.0)


def scale_evidence(rgb: np.ndarray, scales=(1, 2, 4), one_sided: bool = False, thin: int = 0):
    """Boundary strength on the horizontal edges (H, W-1) and the vertical
    edges (H-1, W): the geometric mean over the scales of the colour length of
    the block step. A step that is there at every scale keeps its height;
    noise falls with the scale, and an edge blurred over a pixel or two is a
    step again at scale 2 and 4."""
    lab = np.moveaxis(srgb_to_oklab(rgb), 2, 0)
    h = np.ones(lab.shape[1:2] + (lab.shape[2] - 1,))
    v = np.ones((lab.shape[1] - 1, lab.shape[2]))
    for s in scales:
        h = h * np.sqrt((block_step(lab, s, one_sided) ** 2).sum(axis=0))
        v = v * np.sqrt((block_step(lab.swapaxes(1, 2), s, one_sided) ** 2).sum(axis=0)).T
    h, v = h ** (1.0 / len(scales)), v ** (1.0 / len(scales))
    if thin > 0:
        h = thin_along(h, thin)
        v = thin_along(v.T, thin).T
    return h, v


def thin_along(e: np.ndarray, radius: int) -> np.ndarray:
    """Along each line keep an edge's evidence only if no edge within `radius`
    of it on the same line is stronger: a boundary blurred over a few pixels
    becomes one crack and not a band of them. Not used for regions: thinning
    rows and columns separately lets a transition pixel join one side along
    its row and the other along its column, which opens the boundary."""
    keep = np.ones(e.shape, dtype=bool)
    for k in range(1, radius + 1):
        keep[..., :-k] &= e[..., :-k] >= e[..., k:]
        keep[..., k:] &= e[..., k:] > e[..., :-k]
    return np.where(keep, e, 0.0)
