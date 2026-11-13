"""Regions from boundary evidence on the edges of the pixel grid.

Two steps, neither of which fits anything:

1. atoms: pixels are joined across their weakest edges first, a pair of
   pieces joining only while the edge is no stronger than either piece's own
   strongest joined edge plus k / size (Felzenszwalb and Huttenlocher's rule).
2. regions: atoms are joined in order of the mean evidence along the boundary
   they share, weakest first, until the wanted number is left. A boundary is
   judged whole, so noise on single edges averages out along it.
"""

from __future__ import annotations

import heapq

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def wrap(f):
            return f
        return wrap if not (args and callable(args[0])) else args[0]


@njit(cache=True)
def _find(parent, i):
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:
        parent[i], i = root, parent[i]
    return root


@njit(cache=True)
def _atoms(order, a, b, w, count, k, minimum):
    parent = np.arange(count)
    size = np.ones(count, dtype=np.int64)
    inside = np.zeros(count)
    for e in order:
        ra, rb = _find(parent, a[e]), _find(parent, b[e])
        if ra == rb:
            continue
        if w[e] <= min(inside[ra] + k / size[ra], inside[rb] + k / size[rb]):
            parent[rb] = ra
            size[ra] += size[rb]
            inside[ra] = max(w[e], inside[ra], inside[rb])
    for e in order:   # pieces under the minimum size join their weakest neighbour
        ra, rb = _find(parent, a[e]), _find(parent, b[e])
        if ra != rb and (size[ra] < minimum or size[rb] < minimum):
            parent[rb] = ra
            size[ra] += size[rb]
    labels = np.empty(count, dtype=np.int64)
    for i in range(count):
        labels[i] = _find(parent, i)
    return labels


def _grid_edges(h, v):
    height, width = h.shape[0], v.shape[1]
    index = np.arange(height * width).reshape(height, width)
    a = np.concatenate([index[:, :-1].ravel(), index[:-1].ravel()])
    b = np.concatenate([index[:, 1:].ravel(), index[1:].ravel()])
    w = np.concatenate([h.ravel(), v.ravel()])
    return a, b, w


def atoms(h: np.ndarray, v: np.ndarray, k: float, minimum: int = 4) -> np.ndarray:
    """Label image of the atoms for evidence (h, v) on the grid's edges."""
    a, b, w = _grid_edges(h, v)
    order = np.argsort(w, kind="stable")
    raw = _atoms(order, a, b, w, h.shape[0] * v.shape[1], float(k), int(minimum))
    _, labels = np.unique(raw, return_inverse=True)
    return labels.reshape(h.shape[0], v.shape[1]).astype(np.int32)


def merge_by_boundary(labels: np.ndarray, h: np.ndarray, v: np.ndarray, target: int,
                      full_thickness: float = 4.0) -> np.ndarray:
    """Join neighbouring regions, the pair with the weakest boundary first,
    until `target` regions are left. A boundary's strength is the mean
    evidence along it, scaled down for a region thinner than `full_thickness`
    pixels (twice its area over its perimeter): a ribbon of transition pixels
    along a blurred or antialiased boundary has strong boundaries on both
    sides and would otherwise outlast a faint boundary round a whole object.
    A thin object pays the same price."""
    count = int(labels.max()) + 1
    size = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    perimeter = np.zeros(count)
    def cost(i, j, entry):
        thin = min(2.0 * size[i] / max(perimeter[i], 1.0), 2.0 * size[j] / max(perimeter[j], 1.0))
        return entry[0] / entry[1] * min(1.0, thin / full_thickness)
    a, b, w = _grid_edges(h, v)
    la, lb = labels.ravel()[a], labels.ravel()[b]
    cross = la != lb
    np.add.at(perimeter, la[cross], 1.0)
    np.add.at(perimeter, lb[cross], 1.0)
    lo, hi = np.minimum(la[cross], lb[cross]).astype(np.int64), np.maximum(la[cross], lb[cross]).astype(np.int64)
    key = lo * count + hi
    unique, inverse = np.unique(key, return_inverse=True)
    total = np.bincount(inverse, weights=w[cross])
    number = np.bincount(inverse)
    neighbours = [dict() for _ in range(count)]
    for k_, s_, n_ in zip(unique, total, number):
        i, j = int(k_ // count), int(k_ % count)
        neighbours[i][j] = [s_, n_]
        neighbours[j][i] = neighbours[i][j]
    heap = [(cost(int(k_ // count), int(k_ % count), (s_, n_)), int(k_ // count), int(k_ % count)) for k_, s_, n_ in zip(unique, total, number)]
    heapq.heapify(heap)
    parent = list(range(count))
    alive = count
    while alive > target and heap:
        mean, i, j = heapq.heappop(heap)
        if parent[i] != i or parent[j] != j or j not in neighbours[i]:
            continue
        if abs(cost(i, j, neighbours[i][j]) - mean) > 1e-12:
            continue   # an old entry: the boundary or a region has grown since
        # j joins i
        parent[j] = i
        alive -= 1
        perimeter[i] += perimeter[j] - 2.0 * neighbours[i][j][1]
        size[i] += size[j]
        del neighbours[i][j]
        for m in neighbours[i]:   # i has grown: its other boundaries are priced again
            heapq.heappush(heap, (cost(min(i, m), max(i, m), neighbours[i][m]), min(i, m), max(i, m)))
        for m, (sm, nm) in neighbours[j].items():
            if m == i:
                continue
            del neighbours[m][j]
            if m in neighbours[i]:
                entry = neighbours[i][m]
                entry[0] += sm
                entry[1] += nm
            else:
                entry = [sm, nm]
                neighbours[i][m] = entry
                neighbours[m][i] = entry
            heapq.heappush(heap, (cost(min(i, m), max(i, m), entry), min(i, m), max(i, m)))
        neighbours[j] = {}
    root = np.arange(count)
    for i in range(count):
        r = i
        while parent[r] != r:
            r = parent[r]
        root[i] = r
    _, compact = np.unique(root, return_inverse=True)
    return compact[labels].astype(np.int32)


def segment(rgb: np.ndarray, target: int, *, atom_k: float = 0.02, scales=(1, 2, 4),
            one_sided: bool = False, thin: int = 0):
    """Regions of an image: evidence, atoms, then boundary merging down to `target`."""
    from . import seams
    h, v = seams.scale_evidence(rgb, scales, one_sided, thin)
    first = atoms(h, v, atom_k)
    return merge_by_boundary(first, h, v, target), first, (h, v)
