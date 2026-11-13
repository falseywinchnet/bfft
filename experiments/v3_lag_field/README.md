# v3's lag correlation as a field (2026-11-13)

A part taken out of segmenting v3 and tried on something v3 does not do
with it.

## The part

Each finished v3 texture cell measures four paired lag correlations of the
residual inside the cell (right, down, two diagonals) and takes their
arccos as wave numbers (`_fused_cell_phase_measurements` in
`experiments/segmenting_v3.py`). It is measured once per cell after the
partition exists, and only phases the cell's carriers for reconstruction.
v3's region IDs never see it, and v3 cannot be asked for the true number of
regions of an image made of textures.

## The experiment

`lag_field.py` makes the same measurement in a square window round every
pixel (box sums, no partition): four angles per pixel, or twelve with
reaches of 1, 2 and 4 pixels. `study.py` cuts each of v3's texture truths
into its true number of regions from that field and scores leakage, beside
two controls measured in the same windows: mean and spread, and the
structure tensor. Two cuts are tried: merging atoms across the weakest whole
boundary, and k-means with a majority vote.

    python -m experiments.v3_lag_field.study --v3-root /path/to/full/tree

256 x 256, leakage at the true number of regions (merge | k-means):

| window | case | lag angles | lags 1,2,4 | mean, spread | tensor |
|---|---|---|---|---|---|
| 13 | two scales | 0.004, 0.004 | 0.004, 0.004 | 0.500, 0.486 | 0.474, 0.004 |
| 13 | two directions | 0.029, 0.008 | 0.246, 0.010 | 0.246, 0.246 | 0.246, 0.006 |
| 13 | curve (brick, grass) | 0.464, 0.311 | 0.377, 0.268 | 0.464, 0.404 | 0.464, 0.224 |
| 13 | quadrants (4 textures) | 0.390, 0.327 | 0.231, 0.265 | 0.592, 0.448 | 0.650, 0.294 |
| 25 | two scales | 0.004, 0.008 | 0.004, 0.005 | 0.500, 0.480 | 0.027, 0.007 |
| 25 | two directions | 0.174, 0.014 | 0.246, 0.010 | 0.246, 0.246 | 0.246, 0.006 |
| 25 | curve (brick, grass) | 0.199, 0.048 | 0.142, 0.067 | 0.453, 0.449 | 0.163, 0.139 |
| 25 | quadrants (4 textures) | 0.133, 0.181 | 0.042, 0.312 | 0.682, 0.608 | 0.192, 0.199 |

(0.246 and about 0.5 are the scores of one region for the whole image.)

## What it shows

- The measurement v3 already makes separates textures that match in mean and
  contrast. Scale alone: under 1% leakage. Direction alone: about 1% with
  k-means. Mean and spread are at chance on both, as they must be.
- On those two it is no better than the structure tensor (0.4 to 0.7%). The
  claim in SEGMENTING_V3.md that first differences fold the finest texture
  does not bite on these truths (periods 6 to 13).
- On photographed textures at a 25-pixel window it is better than the tensor
  in its best cut: brick against grass 4.8% (tensor 13.9%), four quadrants
  4.2% with reaches 1, 2, 4 (tensor 19%). At 13 pixels nothing works there.
- The two cuts disagree a lot (quadrants: 0.042 by merging, 0.312 by k-means
  with the same field). The field is good; neither cut is reliable yet.
  The boundary it finds is rounded to about half a window
  (`lag_field_window25.png`: image, two of the angles, the two cuts).

Not done: putting the field into v3 (as a term in the compound quotient's
region distance, or as a channel of the seam evidence in
`conv_seam_segmenting`), natural images, and a cut that is stable.

## E-means for the cut

`study.py` also cuts with E-means (Faiss contrib `NumpyEmeans`, default
recipe, one start) beside k-means from one start. They give the same
regions on every case and window to within 0.001 leakage, except four
quadrants with lags 1,2,4 at window 25, where E-means and one-start k-means
both give 0.206 and the tightest of four k-means starts gives 0.312. With 2
to 4 centres and 65 536 points there is no bad local minimum for E-means to
escape; the lower-cost clustering is the worse segmentation. The cut's
weakness is that the clustering cost has no notion of where a pixel is, not
how well the cost is minimised.

## Wired into v3's compound quotient

`compound_with_lag.py` adds the squared difference of two leaves' mean lag
angles to the compound barrier (measured on v3's texture residual, scaled
down where a leaf has little texture energy), and cuts v3's unchanged graph.

    python -m experiments.v3_lag_field.compound_with_lag --v3-root /path/to/full/tree

Leakage, weight of the lag term 0 (v3 as it is), 1, 4, 16:

| case | at v3's count | true count, whole-boundary cut |
|---|---|---|
| two scales | 0.0063, 0.0051, 0.0046, 0.0032 | 0.499, 0.499, 0.499, 0.499 |
| two directions | 0.0400, 0.0199, 0.0202, 0.0172 | 0.246, 0.032, 0.246, 0.246 |
| curve (brick, grass) | 0.0064, 0.0206, 0.0153, 0.0227 | 0.464 at every weight |
| quadrants | 0.0202, 0.0416, 0.0317, 0.0340 | 0.745, 0.541, 0.541, 0.545 |
| shapes | 0.0879, 0.0017, 0.0034, 0.0351 | 0.090, 0.090, 0.151, 0.273 |
| shapes, noise 0.02 | 0.0014, 0.0016, 0.0895, 0.1688 | 0.002, 0.262, 0.273, 0.273 |
| shapes, blur 1 | 0.0106, 0.0940, 0.0804, 0.1105 | 0.092, 0.273, 0.270, 0.270 |
| same lightness | 0.0076, 0.0269, 0.0269, 0.0262 | 0.002, 0.253, 0.253, 0.253 |

- v3's own cut (`_adaptive_labels_at_count`) at the true count leaves one
  region and specks on every image, whatever the barrier: leakage is that of
  a single region. Its count control, not its evidence, stops it there.
- Cutting v3's unchanged graph by whole boundaries instead (weight 0) gets
  two of the four step-bounded images right at five regions (0.002).
- The lag term in the barrier helps the scale and direction truths at v3's
  count and hurts photographed textures and most step-bounded images. No
  weight is good everywhere.
- At the true count the texture truths stay unsolved through this graph,
  though the field alone cuts them (table above: 0.4% to 5%). The compound
  leaves on a textured image are tens of thousands of amplitude specks
  (23 222 on brick/grass); a windowed measurement cannot be put back
  together from pairwise distances between specks.

So the compound barrier is the wrong place for it. The field would have to
act before the leaves exist: in the texture population or as its own layer
of texture regions that the quotient then respects.
