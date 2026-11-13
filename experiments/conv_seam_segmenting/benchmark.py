"""Seam regions against segmenting v3 at the same number of regions.

v3 is not in the sparse checkout, so it is run from a tree that has it:

    python -m experiments.conv_seam_segmenting.benchmark --v3-root /path/to/full/tree

For each image v3 is built once (canonical-v2 topology with the compound
quotient and family fusion, as in experiments/compound_segment_benchmark.py).
Each of its label maps gives a region count; the seam regions are then made
with that same count, and both are scored: leakage (undersegmentation error)
and boundary recall against the truth where there is one, and for every image
the number of boundary edges and the mean colour step across them.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from . import regions, seams, truths


def score(labels, truth):
    p = labels.ravel().astype(np.int64)
    t = truth.ravel().astype(np.int64)
    nt = int(t.max()) + 1
    overlap = np.bincount(p * nt + t, minlength=(int(p.max()) + 1) * nt).reshape(-1, nt)
    leak = (overlap.sum() - overlap.max(axis=1).sum()) / len(t)
    ht, vt = truth[:, 1:] != truth[:, :-1], truth[1:] != truth[:-1]
    hp, vp = labels[:, 1:] != labels[:, :-1], labels[1:] != labels[:-1]
    return float(leak), float(((ht & hp).sum() + (vt & vp).sum()) / max(ht.sum() + vt.sum(), 1))


def boundary(labels, lab):
    h, v = labels[:, 1:] != labels[:, :-1], labels[1:] != labels[:-1]
    eh = np.sqrt(((lab[:, 1:] - lab[:, :-1]) ** 2).sum(axis=2))
    ev = np.sqrt(((lab[1:] - lab[:-1]) ** 2).sum(axis=2))
    count = int(h.sum() + v.sum())
    return count, float((eh[h].sum() + ev[v].sum()) / max(count, 1))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-root", required=True)
    parser.add_argument("--side", type=int, default=256)
    args = parser.parse_args()
    for sub in ("", "/viewer", "/experiments"):
        sys.path.insert(0, args.v3_root + sub)
    import experiments
    experiments.__path__.append(args.v3_root + "/experiments")   # this package is already loaded from here
    from experiments.segmenting_v3 import SegmentingV3Config, build_segmenting_v3
    from experiments.compound_segment_benchmark import _fit_side
    from port_needed.fast_image_ops import resize
    from viewer import gallery

    images = []
    for name, kw in truths.CASES.items():
        rgb, truth = truths.shapes(args.side, **kw)
        images.append((name, rgb, truth))
    for name, loader in (("texture: curve", gallery._seg_curve), ("texture: quadrants", gallery._seg_quads),
                         ("texture: two scales", gallery._seg_frequency), ("texture: two directions", gallery._seg_orientation)):
        image, truth = loader(args.side)
        rgb = _fit_side(image, args.side)
        if truth.shape != rgb.shape[:2]:
            truth = resize(np.asarray(truth, dtype=np.float64), rgb.shape[:2], order=0, anti_aliasing=False).astype(np.int32)
        images.append((name, rgb, truth))
    for name in ("page", "camera", "coffee", "pikachu", "golden_gate"):
        try:
            images.append((name, _fit_side(gallery.load(name), args.side), None))
        except Exception as error:  # an image that is not on this machine
            print("skipped", name, type(error).__name__)

    config = SegmentingV3Config(structural_topology="canonical_v2", structural_allocation_side=min(args.side, 512),
                                structural_flow_sweeps=1, compound_segmentation=True, region_posterization=True,
                                region_family_fusion=True, threads=4)
    build_segmenting_v3(images[0][1], config)   # compile
    regions.segment(images[0][1], 8)
    for name, rgb, truth in images:
        lab = seams.srgb_to_oklab(rgb)
        started = time.perf_counter()
        result = build_segmenting_v3(rgb, config)
        v3_ms = 1e3 * (time.perf_counter() - started)
        maps = {"v3 atoms": result["texture_labels"], "v3 compound": result["compound_segmentation"]["labels"]}
        family = result.get("region_family_fusion")
        if isinstance(family, dict) and "labels" in family:
            maps["v3 families"] = family["labels"]
        started = time.perf_counter()
        h, v = seams.scale_evidence(rgb)
        first = regions.atoms(h, v, 0.02)
        evidence_ms = 1e3 * (time.perf_counter() - started)
        print("== %s %s   v3 %.0f ms; seam evidence and atoms %.0f ms (%d atoms)" % (name, rgb.shape[:2], v3_ms, evidence_ms, first.max() + 1))
        counts = sorted({int(np.unique(m).size) for m in maps.values()} | ({int(truth.max()) + 1} if truth is not None else set()))
        for label, m in maps.items():
            _, m = np.unique(m, return_inverse=True)
            m = m.reshape(rgb.shape[:2])
            row = "   %-12s %6d regions  boundary %6d edges, mean step %.4f" % ((label, m.max() + 1) + boundary(m, lab))
            if truth is not None:
                row += "   leak %.4f  recall %.3f" % score(m, truth)
            print(row)
        for k in counts:
            started = time.perf_counter()
            m = regions.merge_by_boundary(first, h, v, k)
            ms = 1e3 * (time.perf_counter() - started)
            row = "   %-12s %6d regions  boundary %6d edges, mean step %.4f" % (("seam", m.max() + 1) + boundary(m, lab))
            if truth is not None:
                row += "   leak %.4f  recall %.3f" % score(m, truth)
            print(row + "   merge %.0f ms" % ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
