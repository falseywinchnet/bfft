"""CONV lines over arrays of samples (NumPy, vectorised along the last axis).

This is the admission of one CONV cell as in the CONV paper and in
``conv-teapot/src/conv_line.hpp`` (``compile_cell`` with no bubble), written
for whole arrays: every cell of every line at once. A line may carry cuts: a
cut on the edge between samples i and i+1 means nothing is fitted across it,
and the jets of the samples beside it are one-sided.

Scaled jets: m = h y', q = h^2 y'' at a node, from its neighbours.
"""

from __future__ import annotations

import numpy as np


def _shift(y: np.ndarray, k: int) -> np.ndarray:
    """y[..., i + k] with the ends repeated (values there are never used
    by a jet whose run does not reach them)."""
    if k == 0:
        return y
    out = np.empty_like(y)
    if k > 0:
        out[..., :-k] = y[..., k:]
        out[..., -k:] = y[..., -1:]
    else:
        out[..., -k:] = y[..., :k]
        out[..., :-k] = y[..., :1]
    return out


def runs(shape: tuple, cuts: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """How many samples lie to the left and right of each sample before a
    cut or the end of the line, capped at 3."""
    n = shape[-1]
    left = np.minimum(np.arange(n), 3) * np.ones(shape, dtype=np.int8)
    right = np.minimum(n - 1 - np.arange(n), 3) * np.ones(shape, dtype=np.int8)
    left = left.astype(np.int8)
    right = right.astype(np.int8)
    if cuts is not None:
        cut = np.asarray(cuts, dtype=bool)
        for reach in (1, 2, 3):
            # the cut on edge i - reach ends the left run of sample i at reach - 1 samples
            hit = np.zeros(shape, dtype=bool)
            hit[..., reach:] = cut[..., : n - reach]
            left = np.where(hit, np.minimum(left, reach - 1), left)
            # the cut on edge i + reach - 1 ends its right run
            hit = np.zeros(shape, dtype=bool)
            hit[..., : n - reach] = cut[..., reach - 1 :]
            right = np.where(hit, np.minimum(right, reach - 1), right)
    return left, right


def jets(y: np.ndarray, cuts: np.ndarray | None = None,
         left: np.ndarray | None = None, right: np.ndarray | None = None):
    """Scaled jets (m, q) of every sample from the samples in its run."""
    y = np.asarray(y, dtype=np.float64)
    if left is None or right is None:
        left, right = runs(y.shape, cuts)
    c = {k: _shift(y, k) for k in (-3, -2, -1, 0, 1, 2, 3)}
    m = np.zeros_like(y)
    q = np.zeros_like(y)

    def put(mask, mv, qv):
        np.copyto(m, mv, where=mask)
        np.copyto(q, qv, where=mask)

    both = (left >= 1) & (right >= 1)
    # central, three samples
    put(both, (c[1] - c[-1]) / 2.0, c[-1] - 2.0 * c[0] + c[1])
    # interior, five samples
    put((left >= 2) & (right >= 2),
        (c[-2] - 8.0 * c[-1] + 8.0 * c[1] - c[2]) / 12.0,
        (16.0 * c[1] - c[2] - 30.0 * c[0] + 16.0 * c[-1] - c[-2]) / 12.0)
    # nothing to the left: first2, first3, first4
    first = left == 0
    put(first & (right == 1), c[1] - c[0], np.zeros_like(y))
    put(first & (right == 2), (4.0 * c[1] - 3.0 * c[0] - c[2]) / 2.0, c[0] - 2.0 * c[1] + c[2])
    put(first & (right >= 3), (18.0 * c[1] - 11.0 * c[0] - 9.0 * c[2] + 2.0 * c[3]) / 6.0,
        2.0 * c[0] - 5.0 * c[1] + 4.0 * c[2] - c[3])
    # nothing to the right: last2, last3, last4
    last = right == 0
    put(last & (left == 1), c[0] - c[-1], np.zeros_like(y))
    put(last & (left == 2), (3.0 * c[0] - 4.0 * c[-1] + c[-2]) / 2.0, c[0] - 2.0 * c[-1] + c[-2])
    put(last & (left >= 3), (11.0 * c[0] - 18.0 * c[-1] + 9.0 * c[-2] - 2.0 * c[-3]) / 6.0,
        2.0 * c[0] - 5.0 * c[-1] + 4.0 * c[-2] - c[-3])
    put(first & last, np.zeros_like(y), np.zeros_like(y))
    return m, q


def _pos(x):
    return np.maximum(x, 0.0)


def _neg(x):
    return np.maximum(-x, 0.0)


def admit(y: np.ndarray, cuts: np.ndarray | None = None):
    """Raw and admitted currents of every cell of every line.

    Returns (a, c), each (..., N-1, 5). The cell between samples i and i+1 is
    a quintic with value y[i] + sum_j c[j] T_j(t); sum_j c[j] = y[i+1] - y[i].
    A cell under a cut is returned as the straight line (it is never drawn).
    """
    y = np.asarray(y, dtype=np.float64)
    n = y.shape[-1]
    m, q = jets(y, cuts)
    ml, ql = m[..., :-1], q[..., :-1]
    mr, qr = m[..., 1:], q[..., 1:]
    delta = y[..., 1:] - y[..., :-1]
    a = np.empty(delta.shape + (5,), dtype=np.float64)
    a[..., 0] = ml / 5.0
    a[..., 1] = ml / 5.0 + ql / 20.0
    a[..., 3] = mr / 5.0 - qr / 20.0
    a[..., 4] = mr / 5.0
    a[..., 2] = delta - a[..., 0] - a[..., 1] - a[..., 3] - a[..., 4]

    cut = np.zeros(delta.shape, dtype=bool) if cuts is None else np.asarray(cuts, dtype=bool)
    has_prev = np.ones(delta.shape, dtype=bool)
    has_prev[..., 0] = False
    has_prev[..., 1:] &= ~cut[..., :-1]
    has_next = np.ones(delta.shape, dtype=bool)
    has_next[..., -1] = False
    has_next[..., :-1] &= ~cut[..., 1:]
    prev_delta = np.zeros_like(delta)
    prev_delta[..., 1:] = delta[..., :-1]
    prev_delta = np.where(has_prev, prev_delta, 0.0)
    next_delta = np.zeros_like(delta)
    next_delta[..., :-1] = delta[..., 1:]
    next_delta = np.where(has_next, next_delta, 0.0)
    # Terminal raw currents of the neighbouring cells: without a seam at the
    # shared node they are this cell's own end currents.
    prev_last = np.where(has_prev, ml / 5.0, 0.0)
    next_first = np.where(has_next, mr / 5.0, 0.0)

    room_pos = np.empty_like(a)
    room_neg = np.empty_like(a)
    head_pos = np.minimum(_pos(prev_delta), _pos(_pos(a[..., 0]) - _neg(prev_last)))
    head_neg = np.minimum(_neg(prev_delta), _pos(_neg(a[..., 0]) - _pos(prev_last)))
    for j in range(5):
        head_pos = np.minimum(head_pos, _pos(a[..., j]))
        head_neg = np.minimum(head_neg, _neg(a[..., j]))
        room_pos[..., j] = head_pos
        room_neg[..., j] = head_neg
    tail_pos = np.minimum(_pos(next_delta), _pos(_pos(a[..., 4]) - _neg(next_first)))
    tail_neg = np.minimum(_neg(next_delta), _pos(_neg(a[..., 4]) - _pos(next_first)))
    for j in range(4, -1, -1):
        tail_pos = np.minimum(tail_pos, _pos(a[..., j]))
        tail_neg = np.minimum(tail_neg, _neg(a[..., j]))
        room_pos[..., j] += tail_pos
        room_neg[..., j] += tail_neg
    total_pos = room_pos.sum(axis=-1)
    total_neg = room_neg.sum(axis=-1)
    plus, minus = _pos(delta), _neg(delta)
    upper_base = plus + np.minimum(total_neg, 4.0 * plus)
    lower_base = minus + np.minimum(total_pos, 4.0 * minus)

    high = room_pos + upper_base[..., None]
    low = -(room_neg + lower_base[..., None])
    clipped = np.minimum(high, np.maximum(low, a))
    down = clipped - low
    up = high - clipped
    residual = clipped.sum(axis=-1) - delta
    lower = residual > 0.0
    capacity = np.where(lower[..., None], down, up)
    mass = np.abs(residual)
    # Capacity threshold: the largest of the five prefix forms over the sorted capacities.
    w = np.sort(capacity, axis=-1)
    threshold = mass / 5.0
    running = np.zeros_like(mass)
    for k, divisor in enumerate((4.0, 3.0, 2.0, 1.0)):
        running = running + w[..., k]
        threshold = np.maximum(threshold, (mass - running) / divisor)
    shift = np.minimum(threshold[..., None], capacity)
    c = np.where(lower[..., None], clipped - shift, clipped + shift)
    if cuts is not None:
        straight = np.repeat(delta[..., None] / 5.0, 5, axis=-1)
        c = np.where(cut[..., None], straight, c)
    return a, c


def basis(t: np.ndarray) -> np.ndarray:
    """T_j(t), j = 0..4: the sum of the quintic Bernstein polynomials above j."""
    t = np.asarray(t, dtype=np.float64)
    s = 1.0 - t
    b = [s**5, 5 * t * s**4, 10 * t**2 * s**3, 10 * t**3 * s**2, 5 * t**4 * s, t**5]
    tail = np.zeros_like(t)
    out = []
    for j in range(4, -1, -1):
        tail = tail + b[j + 1]
        out.append(tail)
    return np.stack(out[::-1], axis=-1)


def evaluate(y: np.ndarray, c: np.ndarray, t: float | np.ndarray) -> np.ndarray:
    """The value of every cell at parameter t (one t for all cells)."""
    return np.asarray(y)[..., :-1] + np.tensordot(c, basis(np.asarray(t)), axes=([-1], [-1]))
