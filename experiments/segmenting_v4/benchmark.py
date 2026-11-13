"""v4 against v3: decibels for the numbers stored, time, and leakage at the
true number of regions.

    python -m experiments.segmenting_v4.benchmark --v3-root /path/to/full/tree

v3 is run at its defaults. Its stored numbers are counted as texture cells x
basis columns x 3 channels (its cartoon cells' numbers are left out, which
favours v3). Saying where the regions are is charged to both at 0.2 of a
number per boundary edge of the label map (about a bit and a half against
eight). v4 is read at the price that gives v3's total, and at the price
that reaches v3's decibels.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from ..conv_seam_segmenting import truths
from . import v4


def leak(labels, truth):
    p = labels.ravel().astype(np.int64)
    t = truth.ravel().astype(np.int64)
    nt = int(t.max()) + 1
    overlap = np.bincount(p * nt + t, minlength=(int(p.max()) + 1) * nt).reshape(-1, nt)
    return float((overlap.sum() - overlap.max(axis=1).sum()) / len(t))


def search(tree, want, key):
    """The price at which at_price(tree)[key] is nearest `want` (bisection on the log of the price)."""
    low, high = 1e-9, 1.0
    for _ in range(28):
        middle = (low * high) ** 0.5
        value = v4.at_price(tree, middle)[key]
        if value > want:   # everything asked for here falls as the price rises
            low = middle
        else:
            high = middle
    return v4.at_price(tree, (low * high) ** 0.5)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-root", required=True)
    parser.add_argument("--sides", default="256,512")
    parser.add_argument("--texture", type=float, default=0.02)
    args = parser.parse_args()
    for sub in ("", "/viewer", "/experiments"):
        sys.path.insert(0, args.v3_root + sub)
    import experiments
    experiments.__path__.append(args.v3_root + "/experiments")
    from experiments.segmenting_v3 import SegmentingV3Config, build_segmenting_v3
    from experiments.compound_segment_benchmark import _fit_side
    from viewer import gallery
    from skimage import data

    sources = {"camera": data.camera(), "astronaut": data.astronaut(), "coffee": data.coffee(), "page": data.page()}
    config = SegmentingV3Config(diagnostic_return_basis=True)
    warm = _fit_side(sources["camera"], 128)
    build_segmenting_v3(warm, config)
    v4.build(warm)
    print("image, side | v3: dB, total, ms | v4: build ms (read ms) | v4 at v3's total: dB | v4 at v3's dB: total")
    for side in (int(s) for s in args.sides.split(",")):
        for name, image in sources.items():
            rgb = _fit_side(image, side)
            best = 1e9
            for _ in range(2):
                t = time.perf_counter()
                result = build_segmenting_v3(rgb, config)
                best = min(best, 1e3 * (time.perf_counter() - t))
            numbers = int(len(result["texture_centers"]) * result["texture_active_basis"].shape[2] * 3)
            cells = result["texture_labels"]
            v3_edges = int(np.count_nonzero(cells[:, 1:] != cells[:, :-1]) + np.count_nonzero(cells[1:] != cells[:-1]))
            v3_total = numbers + 0.2 * v3_edges
            mine = 1e9
            for _ in range(2):
                t = time.perf_counter()
                tree = v4.build(rgb)
                mine = min(mine, 1e3 * (time.perf_counter() - t))
            t = time.perf_counter()
            same_numbers = search(tree, v3_total, "total")
            same_psnr = search(tree, result["record"]["psnr"], "psnr")
            read = 1e3 * (time.perf_counter() - t) / 58
            ceiling = v4.at_price(tree, 0.0)
            reached = "%.0f (%d regions)" % (same_psnr["total"], same_psnr["regions"]) if ceiling["psnr"] >= result["record"]["psnr"] else "not reached (v4 tops out at %.2f dB)" % ceiling["psnr"]
            print("%-9s %4d | %.2f dB, total %7.0f (%d cells x %d columns, %d edges), %5.0f ms | %5.0f ms (%.0f) | %.2f dB (%d regions, %d numbers, %d edges) | %s" % (
                name, side, result["record"]["psnr"], v3_total, len(result["texture_centers"]), result["texture_active_basis"].shape[2], v3_edges, best,
                mine, read, same_numbers["psnr"], same_numbers["regions"], same_numbers["numbers"], same_numbers["boundary"], reached))

    print("\nleakage at the true number of regions (v4 without | with the texture term, weight %g)" % args.texture)
    cases = [(name, *truths.shapes(256, **kw)) for name, kw in truths.CASES.items()]
    for name, loader in (("texture: curve", gallery._seg_curve), ("texture: quadrants", gallery._seg_quads),
                         ("texture: two scales", gallery._seg_frequency), ("texture: two directions", gallery._seg_orientation)):
        image, truth = loader(256)
        grey = np.asarray(image, dtype=np.float64) / 255.0
        cases.append((name, np.repeat(grey[..., None], 3, axis=2), truth))
    for name, rgb, truth in cases:
        k = int(truth.max()) + 1
        print("  %-28s %.4f | %.4f" % (name, leak(v4.at_count(v4.build(rgb), k), truth),
                                        leak(v4.at_count(v4.build(rgb, texture=args.texture), k), truth)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
