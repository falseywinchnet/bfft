"""Can v3's lag correlation, as a field, find a boundary between textures
at the true number of regions?

    python -m experiments.v3_lag_field.study --v3-root /path/to/full/tree

For each of v3's texture truths (and its controls) the image is cut into the
true number of regions three ways from window measurements, and scored by
leakage (the share of pixels outside their region's main true region):

  lag angles     the four arccos lag correlations (v3's measurement)
  lags 1,2,4     the same at reaches of 1, 2 and 4 pixels (twelve angles)
  mean, spread   the window's mean and standard deviation (what a cartoon
                 and a texture-energy term can see)
  tensor         the smoothed structure tensor's three entries, scaled by its
                 trace (direction from first differences)

Two cuts are tried for each: merging atoms across the weakest whole boundary
of the window-to-window step (regions.merge_by_boundary), and k-means on the
measurements followed by a majority vote in the window.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from ..conv_seam_segmenting import regions
from . import lag_field


def leak(labels, truth):
    p = labels.ravel().astype(np.int64)
    t = truth.ravel().astype(np.int64)
    nt = int(t.max()) + 1
    overlap = np.bincount(p * nt + t, minlength=(int(p.max()) + 1) * nt).reshape(-1, nt)
    return float((overlap.sum() - overlap.max(axis=1).sum()) / len(t))


def kmeans(points, k, seed=0, rounds=40):
    rng = np.random.default_rng(seed)
    centres = [points[rng.integers(len(points))]]
    for _ in range(1, k):
        d = np.min([((points - c) ** 2).sum(axis=1) for c in centres], axis=0)
        centres.append(points[rng.choice(len(points), p=d / d.sum())])
    centres = np.array(centres)
    for _ in range(rounds):
        assign = np.argmin(((points[:, None, :] - centres[None]) ** 2).sum(axis=2), axis=1)
        for j in range(k):
            if np.any(assign == j):
                centres[j] = points[assign == j].mean(axis=0)
    return assign


def emeans(points, k, seed=0):
    """E-means (Faiss contrib, arXiv 2611.09501): mini-batch k-means with decaying
    sums and counts and revival of dead clusters, at its own default recipe."""
    from faiss.contrib.e_means import NumpyEmeans
    model = NumpyEmeans(points.shape[1], k, seed=seed)
    model.train(np.ascontiguousarray(points, dtype=np.float32))
    assign = model.assign(np.ascontiguousarray(points, dtype=np.float32))
    return np.asarray(assign[1] if isinstance(assign, tuple) else assign).ravel().astype(np.int64)


def vote(labels, k, window):
    counts = np.stack([lag_field.box((labels == j).astype(np.float64), window) for j in range(k)])
    return np.argmax(counts, axis=0)


def measurements(grey, window):
    angles, energy = lag_field.lag_angles(grey, window)
    n = float(window * window)
    mean = lag_field.box(grey, window) / n
    spread = np.sqrt(np.maximum(energy, 0.0))
    gx = np.zeros_like(grey)
    gy = np.zeros_like(grey)
    gx[:, 1:-1] = 0.5 * (grey[:, 2:] - grey[:, :-2])
    gy[1:-1] = 0.5 * (grey[2:] - grey[:-2])
    jxx, jyy, jxy = (lag_field.box(a, window) for a in (gx * gx, gy * gy, gx * gy))
    trace = np.maximum(jxx + jyy, 1e-30)
    scale = float(np.std(grey)) + 1e-12
    far, _ = lag_field.lag_angles(grey, window, (1, 2, 4))
    return {
        "lag angles": angles,
        "lags 1,2,4": far,
        "mean, spread": np.stack([mean, spread]) / scale * np.pi,
        "tensor": np.stack([(jxx - jyy) / trace, 2.0 * jxy / trace, np.sqrt(trace / n) / scale]) * np.pi / 2,
    }


def cut_both(field, k, window):
    h, v = lag_field.side_step(field, window)
    first = regions.atoms(h, v, 0.5, minimum=window)
    merged = regions.merge_by_boundary(first, h, v, k, full_thickness=float(window))
    points = field.reshape(field.shape[0], -1).T
    best = None
    for seed in range(4):   # the tightest of four starts
        a = kmeans(points, k, seed)
        cost = sum(((points[a == j] - points[a == j].mean(axis=0)) ** 2).sum() for j in range(k) if np.any(a == j))
        if best is None or cost < best[0]:
            best = (cost, a)
    clustered = vote(best[1].reshape(field.shape[1:]), k, window)
    try:
        single = vote(emeans(points, k).reshape(field.shape[1:]), k, window)   # one start, no choosing
        lloyd = vote(kmeans(points, k, 0).reshape(field.shape[1:]), k, window)
    except ImportError:
        single = lloyd = clustered
    return merged, clustered, single, lloyd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-root", required=True)
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--windows", default="13,17,25")
    parser.add_argument("--picture", default="")
    args = parser.parse_args()
    for sub in ("", "/viewer"):
        sys.path.insert(0, args.v3_root + sub)
    from viewer import gallery
    cases = {"curve (brick | grass)": gallery._seg_curve, "quadrants (4 textures)": gallery._seg_quads,
             "two scales": gallery._seg_frequency, "two directions": gallery._seg_orientation}
    tiles = []
    for window in (int(w) for w in args.windows.split(",")):
        print("window %d: leakage at the true number of regions (merge | k-means best of 4 | e-means, one start | k-means, one start)" % window)
        for name, loader in cases.items():
            image, truth = loader(args.side)
            grey = np.asarray(image, dtype=np.float64) / 255.0
            k = int(truth.max()) + 1
            row = "  %-24s" % name
            for key, field in measurements(grey, window).items():
                merged, clustered, single, lloyd = cut_both(field, k, window)
                row += "  %s %.3f | %.3f | %.3f | %.3f" % (key, leak(merged, truth), leak(clustered, truth), leak(single, truth), leak(lloyd, truth))
                if args.picture and key == "lags 1,2,4" and window == 25:
                    tiles.append(np.concatenate([grey, field[0] / np.pi, field[9] / np.pi, merged / max(k - 1, 1), clustered / max(k - 1, 1)], axis=1))
            print(row)
    if args.picture and tiles:
        from PIL import Image
        Image.fromarray((np.clip(np.concatenate(tiles, axis=0), 0, 1) * 255).astype(np.uint8)).save(args.picture)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
