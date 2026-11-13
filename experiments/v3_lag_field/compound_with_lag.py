"""v3's compound quotient with the lag field added to its region distance.

    python -m experiments.v3_lag_field.compound_with_lag --v3-root /path/to/full/tree

v3 is built as usual. Its compound graph (leaves, adjacent pairs, barrier) is
then cut again with one more term in the barrier: the squared difference of
the two leaves' mean lag angles, on the scale of v3's own boundary term:

    barrier = amplitude distance
            + amplitude scale * (boundary hazard + weight * lag distance / its median)

The lag field is measured on v3's own texture residual (target less refined
cartoon), so a step in the cartoon is not in it, and the term is scaled down
where either leaf has little texture energy (energy / (energy + floor)).

Nothing in v3 is changed. At v3's count `_adaptive_labels_at_count` makes the
cut. At the true count that cut leaves one region and a few specks whatever
the barrier is, so the same graph is also cut by joining leaves across the
weakest whole boundary (conv_seam_segmenting.regions.merge_by_boundary, the
barrier of the pair being the evidence on every pixel edge between them).
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from ..conv_seam_segmenting import regions, truths
from . import lag_field
from .study import leak


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-root", required=True)
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--window", type=int, default=25)
    parser.add_argument("--weights", default="0,1,4,16")
    parser.add_argument("--signal", default="residual", choices=("residual", "lightness"))
    parser.add_argument("--energy-floor", type=float, default=1e-4)
    args = parser.parse_args()
    for sub in ("", "/viewer", "/experiments"):
        sys.path.insert(0, args.v3_root + sub)
    import experiments
    experiments.__path__.append(args.v3_root + "/experiments")
    from experiments.segmenting_v3 import SegmentingV3Config, build_segmenting_v3
    from experiments.compound_segment_quotient import _adaptive_labels_at_count
    from viewer import gallery

    images = []
    for name, loader in (("curve (brick | grass)", gallery._seg_curve), ("quadrants (4 textures)", gallery._seg_quads),
                         ("two scales", gallery._seg_frequency), ("two directions", gallery._seg_orientation)):
        image, truth = loader(args.side)
        grey = np.asarray(image, dtype=np.float64) / 255.0
        images.append((name, np.repeat(grey[..., None], 3, axis=2), truth))
    for name in ("shapes", "shapes, noise 0.02", "shapes, blur 1", "same lightness"):
        rgb, truth = truths.shapes(args.side, **truths.CASES[name])
        images.append((name, rgb, truth))
    config = SegmentingV3Config(structural_topology="canonical_v2", structural_allocation_side=min(args.side, 512),
                                structural_flow_sweeps=1, compound_segmentation=True, threads=4)
    weights = [float(w) for w in args.weights.split(",")]
    print("leakage by weight of the lag term (%s): at the true count with v3's cut and with the whole-boundary cut, then at v3's count" % ", ".join("%g" % w for w in weights))
    for name, rgb, truth in images:
        result = build_segmenting_v3(rgb, config)
        compound = result["compound_segmentation"]
        leaves = np.asarray(compound["leaf_labels"], dtype=np.int32)
        count = int(compound["leaf_count"])
        pairs = np.asarray(compound["graph_pairs"], dtype=np.int32)
        population = np.asarray(compound["leaf_population"], dtype=np.float64)
        started = time.perf_counter()
        signal = result["texture_target_lab"][..., 0] if args.signal == "residual" else result["target_lab"][..., 0]
        angles, energy = lag_field.lag_angles(signal, args.window, (1, 2, 4))
        flat = leaves.ravel()
        mean = np.stack([np.bincount(flat, weights=a.ravel(), minlength=count) for a in angles], axis=1)
        mean /= np.maximum(np.bincount(flat, minlength=count), 1)[:, None]
        leaf_energy = np.bincount(flat, weights=np.maximum(energy, 0.0).ravel(), minlength=count) / np.maximum(np.bincount(flat, minlength=count), 1)
        weaker = np.minimum(leaf_energy[pairs[:, 0]], leaf_energy[pairs[:, 1]])
        distance = ((mean[pairs[:, 0]] - mean[pairs[:, 1]]) ** 2).sum(axis=1) * weaker / (weaker + args.energy_floor)
        scale = max(float(np.median(distance[distance > 0])) if np.any(distance > 0) else 0.0, 1e-30)
        lag_ms = 1e3 * (time.perf_counter() - started)
        k = int(truth.max()) + 1
        keys = pairs[:, 0].astype(np.int64) * count + pairs[:, 1]
        key_order = np.argsort(keys)
        sorted_keys = keys[key_order]
        def edge_evidence(barrier, a, b):
            lo, hi = np.minimum(a, b).astype(np.int64), np.maximum(a, b).astype(np.int64)
            at = np.clip(np.searchsorted(sorted_keys, lo * count + hi), 0, len(keys) - 1)
            found = sorted_keys[at] == lo * count + hi
            return np.where((a != b) & found, barrier[key_order[at]], 0.0)
        first, whole, second = [], [], []
        for weight in weights:
            barrier = np.asarray(compound["graph_barrier"], dtype=np.float64) + weight * float(compound["amplitude_scale"]) * distance / scale
            order = np.argsort(barrier, kind="stable").astype(np.int64)
            for target, out in ((k, first), (int(compound["compound_count"]), second)):
                labels, got, _ = _adaptive_labels_at_count(leaves, count, pairs, order, np.ascontiguousarray(barrier), population, target)
                out.append(leak(labels, truth))
            h = edge_evidence(barrier, leaves[:, :-1], leaves[:, 1:])
            v = edge_evidence(barrier, leaves[:-1], leaves[1:])
            whole.append(leak(regions.merge_by_boundary(leaves, h, v, k), truth))
        print("%-24s %6d %7d | v3 cut %s | whole-boundary cut %s | v3 count %s   lag field %.0f ms" % (
            name, compound["atom_count"], count, " ".join("%.3f" % a for a in first), " ".join("%.3f" % a for a in whole),
            " ".join("%.4f" % a for a in second), lag_ms))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
