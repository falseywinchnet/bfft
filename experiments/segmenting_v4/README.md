# Segmenting v4, first form: one tree, sums that add (2026-11-13)

A reformulation, not a refinement of v3. Three stages, nothing iterated,
no region fitted twice.

1. **Evidence.** On every edge of the pixel grid, the step in OKLab between
   block means of 1, 2 and 4 pixels either side (geometric mean over the
   scales). Box sums only.
2. **Tree.** One binary tree over the pixels. Its bottom is the record of a
   single sorted pass that joins pixels across their weakest edges
   (Felzenszwalb-Huttenlocher rule). Above that, regions are joined across
   the weakest whole boundary (mean evidence along it, thin ribbons priced
   down): in rounds, all regions at once, until 512 are left, then one at a
   time, because the order matters at the top and there is little left to
   order.
3. **Readout.** Every node carries sums of products of
   {1, x, y, x^2, xy, y^2} with each other and with L, a, b. A parent's sums
   are its children's added, so the error of a constant, a plane or a
   quadric over *any* node is a small solve on its sums, with no pixel
   visited. Then:
   - `at_count(tree, k)`: the k regions left when the last k-1 merges are
     undone. Segmentation at any count.
   - `at_price(tree, price)`: the nodes, and the model in each, that
     minimise squared error + price x numbers stored, found exactly in one
     pass up the tree and one down. Reconstruction at any rate; a new price
     costs a read (10 to 60 ms), not a rebuild.

What it keeps of what v1 to v3 found: regions are bounded by steps and
shaded smoothly inside; a boundary should be judged whole; segmentation IDs
and reconstruction cells are the same structure read at two depths. What it
drops: Meyer split, population emission, transport fronts, owner upgrade,
ridge offsets, phase graph, cleanup, quotient.

    python -m unittest experiments.segmenting_v4.test_v4
    python -m experiments.segmenting_v4.benchmark --v3-root /path/to/full/tree

## Against v3 (defaults), MacBook

Stored numbers: v3 = texture cells x 19 basis columns x 3 channels (its
cartoon cells left out, in v3's favour); v4 = model numbers of the kept
nodes. Both are also charged 0.2 of a number per boundary edge of their
label map for saying where the regions are (my accounting: about a bit and
a half against eight). "Total" is the sum.

| image | v3 dB | v3 total | v3 ms | v4 build ms | v4 dB at v3's total | v4 total at v3's dB |
|---|---:|---:|---:|---:|---:|---:|
| camera 256 | 38.65 | 84 948 | 122 | 182 | 52.61 | 28 278 |
| astronaut 256 | 36.06 | 86 748 | 120 | 177 | 46.84 | 37 624 |
| coffee 256 | 34.56 | 47 612 | 64 | 107 | 41.48 | 20 085 |
| page 256 | 35.06 | 64 179 | 56 | 87 | 56.91 | 15 921 |
| camera 512 | 38.15 | 392 162 | 486 | 837 | 53.84 | 125 438 |
| astronaut 512 | 36.91 | 274 118 | 486 | 967 | 43.61 | 116 879 |
| coffee 512 | 37.26 | 215 245 | 273 | 601 | 45.11 | 94 922 |
| page 512 | 36.76 | 138 904 | 110 | 227 | 58.18 | 42 895 |

- At v3's total, v4 is 7 to 22 dB higher. It reaches v3's decibels with
  25% to 43% of v3's total.
- It is 1.5 to 2.2 times slower to build. v3's kernels are native and use
  four threads; v4 is NumPy with three small compiled loops. At 256 the
  stages take about 24 (evidence), 17 (pixel pass), 28 (tree) and the rest
  in the node fits (a batch of small solves over every node).
- v4 does it with many more, smaller regions (camera 256 at v3's decibels:
  5 839 regions against 1 406 cells), which is why the map has to be
  charged. The comparison moves with that charge; at 0.2 per edge v4's map
  is about half its total.
- Against plain bicubic down- and up-sampling at equal numbers v4 is 7 to
  10 dB higher (astronaut 256: 35.9 dB at 37 000 against 28.4 dB at 49 152).

Leakage at the true number of regions, 256 x 256:

| case | v4 |
|---|---:|
| shapes | 0.0025 |
| shapes, noise 0.02 | 0.0025 |
| shapes, noise 0.05 | 0.0898 |
| shapes, blur 1 | 0.0025 |
| shapes, blur 1, noise 0.02 | 0.0946 |
| same lightness | 0.0022 |
| same lightness, noise 0.02 | 0.0015 |
| v3's four texture truths | 0.46, 0.75, 0.50, 0.25 (one region each: not solved) |

v3's own cut gives one region and specks at these counts on every case
(experiments/v3_lag_field/README.md).

## What is not in it, and what was tried

- **Texture.** A boundary between two textures is not found. Adding the
  step of v3's lag angles to the evidence (`build(texture=...)`) at weight
  0.02 changed nothing on the texture truths and hurt the blurred shapes.
  The lag field alone cuts those truths (v3_lag_field), so the knowledge is
  there; how it enters the tree is open. Oscillating regions are also
  stored as many small pieces, with no carrier model.
- **Antialiased boundaries.** A boundary a pixel wide in transition costs a
  chain of tiny regions. v3's one-sided ridge inside a cell says the same
  with an offset and an amplitude; v4 has nothing like it yet. This is
  probably the largest number saving left.
- **Leaves as pixels without the sorted pass** gave the same decibels but
  worse regions under noise (0.09 to 0.26 leakage); the pass is kept as the
  tree's bottom.
- **Rounds all the way to the root** were 10 times faster than one merge at
  a time and gave the same decibels, but lost objects at small counts
  (0.10 against 0.0025); hence the switch at 512 regions.
- The HD sizes (1440 x 1799) were not run. The node sums are 42 doubles for
  each of 2P nodes: 1.7 GB there as written.
