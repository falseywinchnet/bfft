"""v3's paired lag correlation, taken out of its texture cells.

In segmenting v3 each finished texture cell measures four lag correlations
(right, down and the two diagonals) of the residual inside the cell and
takes arccos of them as a wave number (`_fused_cell_phase_measurements`). It
is measured once per cell, after the partition exists, and is used only to
phase the cell's carriers for reconstruction.

Here the same measurement is made in a square window round every pixel, so
it is a field: four angles in [0, pi] per pixel that say how fast the image
alternates along x, along y and along each diagonal. Two textures with the
same mean and the same contrast differ in it when they differ in scale or in
direction.
"""

from __future__ import annotations

import numpy as np

LAGS = ((0, 1), (1, 0), (1, 1), (1, -1))   # (down, right): right, down, down-right, down-left


def box(a: np.ndarray, w: int) -> np.ndarray:
    """Sum over the w x w window centred on each pixel (edges repeated)."""
    r = w // 2
    p = np.pad(a, ((r + 1, w - 1 - r), (r + 1, w - 1 - r)), mode="edge")
    c = p.cumsum(axis=0).cumsum(axis=1)
    return c[w:, w:] - c[:-w, w:] - c[w:, :-w] + c[:-w, :-w]


def _shift(a, dy, dx):
    m = max(abs(dy), abs(dx))
    p = np.pad(a, ((m, m), (m, m)), mode="edge")
    return p[m + dy : m + dy + a.shape[0], m + dx : m + dx + a.shape[1]]


def lag_angles(signal: np.ndarray, window: int, reaches=(1,)):
    """(angles, energy): angles is (4 * len(reaches), H, W), arccos of the four
    paired lag correlations of `signal` about its window mean, at each reach
    (v3 uses reach 1 only); energy is the window's variance (where it is near
    zero the angles mean nothing)."""
    s = np.asarray(signal, dtype=np.float64)
    n = float(window * window)
    sum_s = box(s, window)
    mean = sum_s / n
    sum_ss = box(s * s, window)
    angles = np.empty((4 * len(reaches),) + s.shape)
    for k, (reach, (dy, dx)) in enumerate((r, lag) for r in reaches for lag in LAGS):
        q = _shift(s, dy * reach, dx * reach)
        sum_q = box(q, window)
        cross = box(s * q, window) - mean * (sum_s + sum_q) + n * mean * mean
        power = 0.5 * (sum_ss + box(q * q, window)) - mean * (sum_s + sum_q) + n * mean * mean
        angles[k] = np.arccos(np.clip(cross / np.maximum(power, 1e-30), -1.0, 1.0))
    return angles, sum_ss / n - mean * mean


def side_step(field: np.ndarray, window: int):
    """Evidence on the pixel grid's edges from a field (C, H, W) of window
    measurements: across each edge, the length of the difference between the
    window lying just to one side and the window lying just to the other."""
    r = window // 2
    c, height, width = field.shape
    p = np.pad(field, ((0, 0), (r + 1, r + 1), (r + 1, r + 1)), mode="edge")
    # horizontal edges between x and x+1: windows centred at x - r and x + 1 + r
    left = p[:, r + 1 : r + 1 + height, 1 : width]
    right = p[:, r + 1 : r + 1 + height, 2 * r + 3 : 2 * r + 2 + width]
    h = np.sqrt(((right - left) ** 2).sum(axis=0))
    up = p[:, 1 : height, r + 1 : r + 1 + width]
    down = p[:, 2 * r + 3 : 2 * r + 2 + height, r + 1 : r + 1 + width]
    v = np.sqrt(((down - up) ** 2).sum(axis=0))
    return h, v
