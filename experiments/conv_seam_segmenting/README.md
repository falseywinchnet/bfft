# Seam segmenting from CONV lines: a first prototype (2026-11-13)

The question: can segmentation be driven by fitting CONV to the image as
height fields (OKLab L, a, b) and cutting where the fit says the content is
not smooth? This folder holds the pieces that were built to find out, and
what was measured. Summary: the CONV-specific signals did not earn a place
as boundary evidence; a plain multi-scale step with whole-boundary merging
did well on step boundaries and is what `regions.segment` uses.

## Files

- `conv_line.py`: CONV admission for whole arrays of lines (NumPy), with
  cuts and one-sided jets beside them. Ported from the cell compile in
  conv-teapot (`compile_cell`, no bubble).
- `seams.py`: boundary evidence on the pixel grid's edges.
- `regions.py`: atoms (Felzenszwalb-Huttenlocher rule on the evidence), then
  merging by mean evidence along the shared boundary.
- `truths.py`: images with known regions bounded by steps over smooth
  shading (clean, noisy, blurred, and with equal lightness).
- `benchmark.py`: the comparison with segmenting v3 at equal region counts.

Run (Python with NumPy and Numba; v3 needs a tree that has `viewer/`,
`port_needed/` and `experiments/segmenting_v3.py`, which the sparse checkout
leaves out):

    python -m unittest experiments.conv_seam_segmenting.test_conv_seam
    python -m experiments.conv_seam_segmenting.benchmark --v3-root /path/to/full/tree

## What CONV's admission does at an edge

Checked in the test. On smooth data (a cubic) nothing is clipped. At a unit
step the two cells beside the step are clipped by 0.34 each, the step's own
cell by nothing, and the curve does not overshoot. With a cut on the step
the clipping beside it is zero. So "what the admission clipped, and what a
cut gives back" is a real, parameter-free sign of a step.

## It is not good evidence for where a boundary is

Average precision of each signal for "this pixel edge is a true boundary",
256 x 256 shapes image (higher is better):

| case | pixel difference | one-sided jet, linear | one-sided jet, quadratic | admission deficit |
|---|---:|---:|---:|---:|
| clean | 0.889 | 0.928 | 0.679 | 0.507 |
| noise 0.02 | 0.845 | 0.544 | 0.199 | 0.372 |
| noise 0.05 | 0.531 | 0.147 | 0.021 | 0.182 |
| blur 1 | 0.492 | 0.880 | 0.466 | 0.025 |
| blur 1, noise 0.02 | 0.344 | 0.015 | 0.013 | 0.053 |
| equal lightness | 0.951 | 0.981 | 0.783 | 0.537 |
| equal lightness, noise 0.02 | 0.599 | 0.072 | 0.017 | 0.191 |

- The deficit sits beside the step, on both sides, and also wherever noise
  makes the unconstrained quintic ring. It marks a neighbourhood, not an edge.
- One-sided jets carried across an edge are the best signal on clean and on
  blurred images and the worst once there is noise: an interpolant's
  extrapolation amplifies noise (variance 6x for the linear jet, more for
  higher ones).
- Averaging along the supposed edge before the fit made everything worse
  (boundaries at an angle are smeared).

What did help is scale. The difference of block means of 2 and 4 samples
either side of an edge, thinned to its maximum along the line:

| case | scale 1 | scale 2 | scale 4 |
|---|---:|---:|---:|
| noise 0.05 | 0.531 | 0.686 | 0.736 |
| blur 1 | 0.492 | 0.757 | 0.757 |
| blur 1, noise 0.02 | 0.344 | 0.563 | 0.666 |

The one-sided form on block means (each side's block and the one behind it
carry a line across) was level with it when clean and behind it with noise.
`seams.scale_evidence` is the geometric mean of the plain block step over
scales 1, 2 and 4. None of that is CONV.

## Regions, against v3

Regions are made by merging atoms across the boundary with the weakest mean
evidence. Two things were needed: a ribbon of transition pixels along a
blurred boundary has strong boundaries on both sides, so a region thinner
than 4 pixels is priced down by its thickness (thin objects pay too); and
thinning the evidence per row and per column opens boundaries, so it is not
used here.

Step-bounded shapes, five true regions, 256 x 256. v3 (canonical-v2 topology,
compound quotient) cannot be asked for five regions, so each v3 row is at its
own count and the seam row beside it is at that same count:

| case | seam at 5: leak, recall | v3 compound: count, leak, recall | seam at v3's count: leak, recall |
|---|---|---|---|
| clean | 0.0024, 0.859 | 341, 0.0879, 0.750 | 0.0011, 0.939 |
| noise 0.02 | 0.0025, 0.851 | 891, 0.0014, 0.938 | 0.0011, 0.936 |
| noise 0.05 | 0.0891, 0.636 | 1021, 0.2606, 0.398 | 0.0020, 0.885 |
| blur 1 | 0.0027, 0.833 | 360, 0.0106, 0.579 | 0.0017, 0.906 |
| blur 1, noise 0.02 | 0.0936, 0.428 | 891, 0.0946, 0.379 | 0.0050, 0.739 |
| equal lightness | 0.0022, 0.875 | 123, 0.0076, 0.476 | 0.0009, 0.950 (65 regions) |
| equal lightness, noise 0.02 | 0.0015, 0.884 | 1664, 0.0622, 0.812 | 0.0014, 0.925 |

At exactly five regions the seam method loses one whole object in the two
noisiest cases (leak 0.09).

v3's own texture-boundary truths, at v3's counts:

| case | v3 compound: leak, recall | seam: leak, recall | seam at the true count |
|---|---|---|---|
| curve | 0.0064, 0.777 | 0.0072, 0.693 | leak 0.46, recall 0 |
| quadrants | 0.0202, 0.670 | 0.0089, 0.566 | leak 0.75, recall 0 |
| two scales | 0.0063, 0.711 | 0.0037, 0.824 | leak 0.009, recall 0.25 |
| two directions | 0.0400, 0.836 | 0.0141, 0.984 | leak 0.25, recall 0 |

As expected, at the true number of regions seam evidence cannot find a
boundary between two textures: it has no texture model.

Natural images (no truth), same counts: v3's compound regions have about
half the boundary edges and a mean colour step across them 1.5 to 1.6 times
higher (camera: 13 137 edges at 0.108 against 24 501 at 0.066). By v3's own
measure its boundaries are the better placed there.

Time at 256 x 256 on the MacBook: evidence and atoms 17 to 49 ms, merging
5 to 200 ms (a Python heap); v3 100 to 370 ms.

## Where this leaves the idea

- Not supported: CONV admission or one-sided CONV jets as the evidence for
  boundaries. The plain difference at several scales is better as soon as
  there is noise.
- Supported: judging a boundary whole (mean evidence along it) with a price
  on thin ribbons gives low leakage on step-bounded regions, including
  boundaries in colour alone, at any region count including small ones.
- Not tested: CONV sheets with cuts as the model of each region (a seam as a
  literal one-sided interface, as SEGMENTING_RESIDUAL_OWNERSHIP.md asks),
  sub-pixel placement of a boundary from the two one-sided fits, and using
  this evidence inside v3's compound quotient in place of its boundary
  confidence. Pikachu and Golden Gate were not on this machine.
