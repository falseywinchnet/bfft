"""Segmenting v4, first form: one tree, statistics that add.

What the earlier versions showed to be in an image, and how each is held here:

- regions bounded by steps in colour or lightness, shaded smoothly inside:
  boundary evidence at three scales, atoms, and one binary tree made by
  joining regions across the weakest whole boundary;
- that a region's fit needs no pixels once its moments are known: every
  node of the tree carries the sums of products of {1, x, y, x^2, xy, y^2}
  with each other and with the three Lab channels. A parent's sums are its
  children's added. The error of a constant, a plane or a quadric over any
  node is then a 1x1, 3x3 or 6x6 solve on those sums;
- that segmentation and reconstruction are the same object read at two
  depths: the top k nodes are the k regions; for a price per stored number
  the best set of nodes and the best model in each is found in one pass up
  the tree (each node: keep me with my cheapest model, or keep my children's
  best).

There are three stages: evidence, tree, readout. Nothing is iterated and no
region is fitted twice.
"""

from __future__ import annotations

import heapq
import time

import numpy as np

from ..conv_seam_segmenting import regions, seams

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        return (lambda f: f) if not (args and callable(args[0])) else args[0]

ORDERS = (1, 3, 6)   # numbers per channel: constant, plane, quadric


@njit(cache=True)
def _find(parent, i):
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:
        nxt = parent[i]
        parent[i] = root
        i = nxt
    return root


@njit(cache=True)
def _pixel_tree(order, a, b, w, count, k, minimum):
    """The atom pass of conv_seam_segmenting.regions with every union kept:
    pixels joined across their weakest edges first while the edge is no
    stronger than either piece's own strongest joined edge plus k / size,
    then pieces under `minimum` pixels joined to their weakest neighbour.
    Returns (piece of each pixel, tree node of each piece's root, lefts, rights)."""
    parent = np.arange(count)
    size = np.ones(count, dtype=np.int64)
    inside = np.zeros(count)
    node = np.arange(count)
    lefts = np.empty(count, dtype=np.int64)
    rights = np.empty(count, dtype=np.int64)
    n = 0
    for sweep in range(2):
        for e in order:
            ra, rb = _find(parent, a[e]), _find(parent, b[e])
            if ra == rb:
                continue
            if sweep == 0:
                join = w[e] <= min(inside[ra] + k / size[ra], inside[rb] + k / size[rb])
            else:
                join = size[ra] < minimum or size[rb] < minimum
            if join:
                lefts[n] = node[ra]
                rights[n] = node[rb]
                node[ra] = count + n
                n += 1
                parent[rb] = ra
                size[ra] += size[rb]
                inside[ra] = max(w[e], inside[ra], inside[rb])
    piece = np.empty(count, dtype=np.int64)
    for i in range(count):
        piece[i] = _find(parent, i)
    return piece, node, lefts[:n], rights[:n]


@njit(cache=True)
def _add_up(left, right, count, gram, moment, energy):
    for k in range(len(left)):
        a, b, p = left[k], right[k], count + k
        for i in range(gram.shape[1]):
            gram[p, i] = gram[a, i] + gram[b, i]
        for i in range(moment.shape[1]):
            moment[p, i] = moment[a, i] + moment[b, i]
        for i in range(3):
            energy[p, i] = energy[a, i] + energy[b, i]


@njit(cache=True)
def _prune(left, right, count, best, keep, owner):
    for k in range(len(left)):
        both = best[left[k]] + best[right[k]]
        if both < best[count + k]:
            best[count + k] = both
            keep[count + k] = False
    top = len(best) - 1
    owner[top] = top if keep[top] else -1
    for k in range(len(left) - 1, -1, -1):
        chosen = owner[count + k]
        for child in (left[k], right[k]):
            owner[child] = chosen if chosen >= 0 else (child if keep[child] else -1)


@njit(cache=True)
def _round_merges(chosen, lo, hi, node, count, made):
    """Union the chosen pairs in order; returns (root of each region, its node, lefts, rights)."""
    alive = len(node)
    parent = np.arange(alive)
    current = node.copy()
    lefts = np.empty(len(chosen), dtype=np.int64)
    rights = np.empty(len(chosen), dtype=np.int64)
    n = 0
    for e in chosen:
        x, y = lo[e], hi[e]
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        while parent[y] != y:
            parent[y] = parent[parent[y]]
            y = parent[y]
        if x == y:
            continue
        lefts[n] = current[x]
        rights[n] = current[y]
        parent[y] = x
        current[x] = count + made + n
        n += 1
    root = np.empty(alive, dtype=np.int64)
    for i in range(alive):
        r = i
        while parent[r] != r:
            r = parent[r]
        root[i] = r
    return root, current, lefts[:n], rights[:n]


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    m2 = np.array([[1.0, 0.3963377774, 0.2158037573],
                   [1.0, -0.1055613458, -0.0638541728],
                   [1.0, -0.0894841775, -1.2914855480]])
    m1 = np.array([[4.0767416621, -3.3077115913, 0.2309699292],
                   [-1.2684380046, 2.6097574011, -0.3413193965],
                   [-0.0041960863, -0.7034186147, 1.7076147010]])
    linear = ((lab @ m2.T) ** 3) @ m1.T
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def merge_tree(labels: np.ndarray, h: np.ndarray, v: np.ndarray, full_thickness: float = 4.0,
               initial_nodes=None, next_node=None):
    """The whole merge order of regions.merge_by_boundary, down to one region.

    Nodes 0..n-1 are the atoms; node n+i is the i-th merge, with children
    left[i] and right[i]."""
    count = int(labels.max()) + 1
    size = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    perimeter = np.zeros(count)
    a, b, w = regions._grid_edges(h, v)
    la, lb = labels.ravel()[a], labels.ravel()[b]
    cross = la != lb
    np.add.at(perimeter, la[cross], 1.0)
    np.add.at(perimeter, lb[cross], 1.0)
    lo = np.minimum(la[cross], lb[cross]).astype(np.int64)
    hi = np.maximum(la[cross], lb[cross]).astype(np.int64)
    unique, inverse = np.unique(lo * count + hi, return_inverse=True)
    total = np.bincount(inverse, weights=w[cross])
    number = np.bincount(inverse)
    neighbours = [dict() for _ in range(count)]
    for key, s_, n_ in zip(unique.tolist(), total.tolist(), number.tolist()):
        i, j = divmod(key, count)
        entry = [s_, n_]
        neighbours[i][j] = entry
        neighbours[j][i] = entry

    def cost(i, j, entry):
        thin = min(2.0 * size[i] / max(perimeter[i], 1.0), 2.0 * size[j] / max(perimeter[j], 1.0))
        return entry[0] / entry[1] * min(1.0, thin / full_thickness)

    heap = [(cost(i, j, e), i, j) for i in range(count) for j, e in neighbours[i].items() if i < j]
    heapq.heapify(heap)
    alive = [True] * count
    node = list(range(count)) if initial_nodes is None else [int(n) for n in initial_nodes]   # the tree node each live region is
    base = count if next_node is None else int(next_node)
    left, right = [], []
    while heap:
        price, i, j = heapq.heappop(heap)
        if not (alive[i] and alive[j]) or j not in neighbours[i]:
            continue
        if abs(cost(i, j, neighbours[i][j]) - price) > 1e-12:
            continue
        left.append(node[i])
        right.append(node[j])
        node[i] = base + len(left) - 1
        alive[j] = False
        perimeter[i] += perimeter[j] - 2.0 * neighbours[i][j][1]
        size[i] += size[j]
        del neighbours[i][j]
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
        neighbours[j] = {}
        for m, entry in neighbours[i].items():
            heapq.heappush(heap, (cost(min(i, m), max(i, m), entry), min(i, m), max(i, m)))
    # pieces that never touched (none on a connected grid) are joined last
    roots = [node[i] for i in range(count) if alive[i]]
    while len(roots) > 1:
        left.append(roots.pop())
        right.append(roots.pop())
        roots.append(base + len(left) - 1)
    return np.array(left, dtype=np.int64), np.array(right, dtype=np.int64)


def _monomials(height, width):
    y, x = np.meshgrid(np.linspace(-1.0, 1.0, height), np.linspace(-1.0, 1.0, width), indexing="ij")
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1).reshape(-1, 6)


PAIRS = [(i, j) for i in range(6) for j in range(i, 6)]   # the 21 distinct products of the monomials


def node_statistics(labels, lab, left, right):
    """Every node's sums: the 21 products of monomials, the 18 products of a
    monomial with a channel, and the 3 squared channels."""
    count = int(labels.max()) + 1
    flat = labels.ravel()
    phi = _monomials(*labels.shape)
    value = lab.reshape(-1, 3)
    nodes = count + len(left)
    gram = np.zeros((nodes, 21))
    moment = np.zeros((nodes, 18))
    energy = np.zeros((nodes, 3))
    identity = count == flat.size and np.array_equal(flat, np.arange(count))
    def total(weights):
        return weights if identity else np.bincount(flat, weights=weights, minlength=count)
    for n, (i, j) in enumerate(PAIRS):
        gram[:count, n] = total(phi[:, i] * phi[:, j])
    for i in range(6):
        for c in range(3):
            moment[:count, i * 3 + c] = total(phi[:, i] * value[:, c])
    for c in range(3):
        energy[:count, c] = total(value[:, c] ** 2)
    _add_up(left, right, count, gram, moment, energy)
    return gram, moment, energy


def node_fits(gram, moment, energy):
    """For each order: coefficients (nodes, 6, 3), zero beyond the order, and
    the summed squared error over the three channels (nodes,)."""
    nodes = len(gram)
    full_gram = np.empty((nodes, 6, 6))
    for n, (i, j) in enumerate(PAIRS):
        full_gram[:, i, j] = full_gram[:, j, i] = gram[:, n]
    full_moment = moment.reshape(nodes, 6, 3)
    population = gram[:, 0]
    coefficients, errors = [], []
    for m in ORDERS:
        full = np.zeros((nodes, 6, 3), dtype=np.float32)
        if m == 1:   # the mean
            mean = full_moment[:, 0] / np.maximum(population, 1.0)[:, None]
            full[:, 0] = mean
            error = np.maximum(energy - full_moment[:, 0] * mean, 0.0).sum(axis=1)
        else:        # only nodes with more pixels than numbers can carry this order
            able = np.flatnonzero(population > m + 0.5)
            g = full_gram[able, :m, :m] + 1e-9 * np.eye(m)[None] * population[able, None, None]
            solved = np.linalg.solve(g, full_moment[able, :m])
            full[able, :m] = solved
            error = np.full(nodes, np.inf)
            error[able] = np.maximum(energy[able] - (full_moment[able, :m] * solved).sum(axis=1), 0.0).sum(axis=1)
        coefficients.append(full)
        errors.append(error)
    return coefficients, np.stack(errors, axis=1)


OUTLINE = 0.4   # numbers charged per sqrt(pixel) of a region for saying where it is (see README)


def prune(left, right, errors, price, population=None):
    """The set of nodes, and the order in each, that minimises
    squared error + price * (numbers stored + the region's outline charge).
    One pass up, one pass down."""
    count = len(errors) - len(left)
    own = errors + price * 3.0 * np.array(ORDERS)[None]
    if population is not None:
        own = own + price * OUTLINE * np.sqrt(population)[:, None]
    best_order = np.argmin(own, axis=1)
    best = own[np.arange(len(own)), best_order].copy()
    keep = np.ones(len(errors), dtype=np.bool_)
    owner = np.full(len(errors), -1, dtype=np.int64)
    _prune(left, right, count, best, keep, owner)
    return owner[:count], best_order


def top_regions(left, right, count, k):
    """Atom -> region for the k regions left when the last k-1 merges are undone."""
    stop = max(len(left) - (k - 1), 0)
    region = np.arange(count + len(left))
    for i in range(stop - 1, -1, -1):   # a parent is numbered after its children: top down
        region[left[i]] = region[right[i]] = region[count + i]
    return np.unique(region[:count], return_inverse=True)[1]


def merge_tree_rounds(labels: np.ndarray, h: np.ndarray, v: np.ndarray, full_thickness: float = 4.0,
                      finish_at: int = 512, initial_nodes=None, next_node=None):
    """The merge tree in rounds, all regions at once.

    Each round every region names its weakest boundary. The named boundaries
    no stronger than the median of them are merged, weakest first; the
    boundaries between the new regions are then added up from the old ones.
    A boundary is only ever compared with others of the same round, so the
    order differs from the one-at-a-time order in `merge_tree`, but no region
    is made to cross a strong boundary while weak ones remain elsewhere.

    Once `finish_at` regions or fewer are left, the rest of the tree is made
    one merge at a time (`merge_tree`): the top of the tree is where the
    order matters, and there are few regions left to order."""
    count = int(labels.max()) + 1
    a, b, w = regions._grid_edges(h, v)
    la, lb = labels.ravel()[a].astype(np.int64), labels.ravel()[b].astype(np.int64)
    cross = la != lb
    lo, hi = np.minimum(la[cross], lb[cross]), np.maximum(la[cross], lb[cross])
    key, inverse = np.unique(lo * count + hi, return_inverse=True)
    total = np.bincount(inverse, weights=w[cross])
    number = np.bincount(inverse).astype(np.float64)
    lo, hi = key // count, key % count
    size = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    node = np.arange(count, dtype=np.int64) if initial_nodes is None else np.asarray(initial_nodes, dtype=np.int64)
    base = count if next_node is None else int(next_node)
    alive = count
    left, right = [], []
    where = np.arange(count)        # atom -> live region
    while alive > 1:
        if alive <= finish_at:
            more_left, more_right = merge_tree(where[labels], h, v, full_thickness, node, base + len(left))
            return (np.concatenate([np.array(left, dtype=np.int64), more_left]),
                    np.concatenate([np.array(right, dtype=np.int64), more_right]))
        if len(lo) == 0:   # pieces that do not touch
            left.append(int(node[0]))
            right.append(int(node[1]))
            node = np.concatenate([[base + len(left) - 1], node[2:]])
            size = np.concatenate([[size[0] + size[1]], size[2:]])
            where = np.maximum(where - 1, 0)
            alive -= 1
            continue
        perimeter = np.bincount(lo, weights=number, minlength=alive) + np.bincount(hi, weights=number, minlength=alive)
        thin = 2.0 * size / np.maximum(perimeter, 1.0)
        price = total / number * np.minimum(1.0, np.minimum(thin[lo], thin[hi]) / full_thickness)
        best = np.full(alive, np.inf)
        np.minimum.at(best, lo, price)
        np.minimum.at(best, hi, price)
        limit = np.median(best[np.isfinite(best)])
        named = ((price == best[lo]) | (price == best[hi])) & (price <= limit)
        chosen = np.flatnonzero(named)
        chosen = chosen[np.argsort(price[chosen], kind="stable")]
        root, current, new_left, new_right = _round_merges(chosen, lo, hi, node, base, len(left))
        left.extend(new_left.tolist())
        right.extend(new_right.tolist())
        kept, compact = np.unique(root, return_inverse=True)
        node = current[kept]
        where = compact[where]
        size = np.bincount(compact, weights=size)
        alive = len(kept)
        nl, nh = compact[lo], compact[hi]
        outer = nl != nh
        nl, nh = np.minimum(nl[outer], nh[outer]), np.maximum(nl[outer], nh[outer])
        key, inverse = np.unique(nl * alive + nh, return_inverse=True)
        total = np.bincount(inverse, weights=total[outer])
        number = np.bincount(inverse, weights=number[outer])
        lo, hi = key // alive, key % alive
    return np.array(left, dtype=np.int64), np.array(right, dtype=np.int64)


def texture_evidence(lightness: np.ndarray, window: int = 17, floor: float = 1e-4):
    """The step, window to window, of v3's lag angles (reaches 1, 2, 4),
    each angle scaled down where its window has little variance."""
    from ..v3_lag_field import lag_field
    angles, energy = lag_field.lag_angles(lightness, window, (1, 2, 4))
    energy = np.maximum(energy, 0.0)
    return lag_field.side_step(angles * np.sqrt(energy / (energy + floor))[None], window)


def build(rgb: np.ndarray, atom_k: float = 0.001, scales=(1, 2, 4), texture: float = 0.0,
          rounds: bool = True) -> dict:
    """Evidence, atoms, tree and node fits for an image. Read it with `at_price` or `at_count`.

    `texture` is the weight of the lag-angle step in the evidence (0: steps
    in colour and lightness only). The tree's leaves are the pixels: its
    lowest part is the record of the pixel-joining pass, the rest is made by
    whole boundaries."""
    times = {}
    t = time.perf_counter()
    lab = seams.srgb_to_oklab(rgb)
    h, v = seams.scale_evidence(rgb, scales)
    if texture > 0.0:
        th, tv = texture_evidence(lab[..., 0])
        h, v = h + texture * th, v + texture * tv
    times["evidence"] = time.perf_counter() - t
    t = time.perf_counter()
    pixels = lab.shape[0] * lab.shape[1]
    a, b, w = regions._grid_edges(h, v)
    piece, piece_node, low_left, low_right = _pixel_tree(np.argsort(w, kind="stable"), a, b, w, pixels, float(atom_k), 2)
    kept, compact = np.unique(piece, return_inverse=True)
    atoms = compact.reshape(lab.shape[:2]).astype(np.int32)
    times["atoms"] = time.perf_counter() - t
    t = time.perf_counter()
    grow = merge_tree_rounds if rounds else merge_tree
    high_left, high_right = grow(atoms, h, v, initial_nodes=piece_node[kept], next_node=pixels + len(low_left))
    left = np.concatenate([low_left, high_left])
    right = np.concatenate([low_right, high_right])
    times["tree"] = time.perf_counter() - t
    t = time.perf_counter()
    leaves = np.arange(pixels, dtype=np.int32).reshape(lab.shape[:2])
    gram, moment, energy = node_statistics(leaves, lab, left, right)
    coefficients, errors = node_fits(gram, moment, energy)
    population = gram[:, 0].copy()
    times["fits"] = time.perf_counter() - t
    return {"rgb": rgb, "lab": lab, "atoms": leaves, "pieces": atoms, "left": left, "right": right,
            "coefficients": coefficients, "errors": errors, "population": population, "evidence": (h, v), "seconds": times}


def at_price(tree: dict, price: float) -> dict:
    """The best regions and models for `price` per stored number, drawn."""
    owner, order = prune(tree["left"], tree["right"], tree["errors"], price, tree["population"])
    nodes, compact = np.unique(owner, return_inverse=True)
    labels = compact[tree["atoms"]]
    stacked = np.stack(tree["coefficients"])            # (orders, nodes, 6, 3)
    chosen = stacked[order[nodes], nodes]               # (regions, 6, 3)
    phi = _monomials(*labels.shape)
    lab = np.einsum("pi,pic->pc", phi, chosen[labels.ravel()]).reshape(labels.shape + (3,))
    out = oklab_to_srgb(lab)
    mse = float(np.mean((out - tree["rgb"]) ** 2))
    edges = int(np.count_nonzero(labels[:, 1:] != labels[:, :-1]) + np.count_nonzero(labels[1:] != labels[:-1]))
    numbers = int(3 * np.array(ORDERS)[order[nodes]].sum())
    return {"labels": labels.astype(np.int32), "rgb": out, "lab": lab, "regions": len(nodes),
            "numbers": numbers, "boundary": edges, "total": numbers + 0.2 * edges,
            "psnr": float(-10.0 * np.log10(max(mse, 1e-30)))}


def at_count(tree: dict, k: int) -> np.ndarray:
    count = int(tree["atoms"].max()) + 1
    return top_regions(tree["left"], tree["right"], count, k)[tree["atoms"]].astype(np.int32)
