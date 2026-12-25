# PHerc1545: ink on an expanded, recto-fitted sheet surface (submission 2)

**Scroll:** PHerc1545. The scan is `20250821151648-9.362um-1.2m-113keV-masked.zarr` (9.362 µm, 113 keV), from the public Vesuvius
Challenge open data.

**Submission image:** `PHerc1545_text_surface_02.png`. It is named after the mesh in `mesh/PHerc1545_text_surface_02/`.
- It shows an ink prediction (the mean of reader-v3 and the Studio soft-loss model, see "Ink") in solid yellow, over a CT render of the
  same mesh.
- The CT render is the maximum over layers 8–18 of a 36-layer render (layer 18 = the mesh surface). In those layers the fibres and the
  crackle in the strokes are visible.
- Reading orientation, with a 1 cm scale bar.
- The mesh covers 24.85 cm² (283,494 cells at 10 voxels per cell).

This submission has no letter labels or measurements. Earlier submission: `../submission_pherc1545_letters/` (first text surface,
papyrologist reading).

## Folder contents

| Path | What it is |
|---|---|
| `PHerc1545_text_surface_02.png` | **submission image**: ink (mean of reader-v3 and Studio) in solid yellow over CT max 8–18, 1 cm bar |
| `mesh/PHerc1545_text_surface_02/` | the mesh in tifxyz format, already flattened (`x.tif y.tif z.tif meta.json`; `cut_mask.png` = the last hand mask) |
| `supplemental/01_ink_mean_v3_studio_1cm.png` | the ink composite alone (no CT) |
| `supplemental/02_reader-v3_mean_w6-9_1cm.png` | reader-v3 alone, mean of windows 6–9 |
| `supplemental/02b_studio_mean_t24-26_1cm.png` | Studio alone, mean of the two depth placements |
| `supplemental/03_reader-v3_each_window.jpg` | each reader-v3 window (6, 7, 8, 9) on its own |
| `supplemental/03b_studio_each_depth.jpg` | each Studio depth placement on its own |
| `supplemental/04_CT_max8-18_1cm.png` | CT alone: the submission image's CT (max of layers 8–18) |
| `supplemental/04b_CT_mean6-22_1cm.png` | CT alone: mean of layers 6–22 (fibre continuity over the whole mesh) |
| `supplemental/ink_mean_v3_studio.{tif,npy}` | the composite ink map itself (uint8), in the mesh's own (unrotated) frame |
| `scripts/` | the scripts of every step below (Python 3, numpy / scipy / tifffile / zarr / opencv / torch) |

All images except `03*` are full resolution: 1 px = 1 voxel = 9.362 µm on the surface. 1 cm = 1068 px.

## Methodology

### 1. Segmentation: growing the sheet

- **Tracer.** Sheets were grown with Volume Cartographer's `vc_grow_seg_from_seed`:
  - It follows the m7 surface prediction (`PHerc1545/representations/predictions/surfaces/…-surface-m7-L0-th0.2.zarr`) and the
    PHerc1545 normal grids.
  - Steps were 20 voxels on the standard normal grid, or 5 voxels on a dense normal grid.
- **Tracer fix** (`scripts/patch_seedplane.py`). The stock tracer always starts its first quad in the x–y plane (normal +z), so it
  could only follow sheets running roughly parallel to the x–y plane.
  - We added a `seed_normal` parameter. The first quad starts in the sheet's plane: vy = world z projected into the plane, vx = vy × n.
  - Every seed takes its normal from the existing sheet (`seed_normals.py`: base normal at the nearest cell, smoothed over 7×7 cells).
- **Seeds.** Seeds were picked automatically (`overnight_seeds.py`) or by hand:
  - automatic seeds sit 6–14 cells inside an edge or a hole, on good papyrus texture, away from earlier seeds and hand-masked areas;
  - hand-picked seeds follow long, confident fibres into unknown regions.
- **Cleaning** (`dense_clean.py`). Every grown piece was cleaned against the current sheet:
  - keep cells with papyrus texture ≥ 0.45 (FFT orientation score on sliding tiles of a CT render, `texture_score.py`);
  - cut cells lying on another wrap (≤ 25 vox laterally from our sheet but ≥ 12 vox off it along the normal);
  - keep the largest component;
  - flip ("un-mirror") pieces whose normals disagree with the sheet.

### 2. Joining: seam-only

- **Join** (`flatten_join_seam.py`, `post3.sh`). Pieces were joined to the sheet one at a time, largest first:
  1. matching close cells in 3D;
  2. a depth match along the normal;
  3. a joint ARAP + straight-fibre flattening (AFV v2 fibres) of only a 400-voxel band around the seam. The rest of the sheet is frozen
     and the band's outer ring is pinned.
- **Fold gate.** Joins with more than 300 folded triangles were rejected.
- **Approval and masks.** The user approved or rejected every joined piece from per-piece before/after views (`piece_views.py`), and
  masked bad areas by hand in a mask painter (`apply_mask.py`).
- **Skip check.** `seam_skip_check.py` measures, per piece, how far it sits off the sheet across the seam, to catch pieces that hopped
  to a neighbouring wrap. The last two growth batches were rejected in full.

### 3. Refinement of the whole surface

- **Recto fit (±6 voxels)** (`full_recto.sh` → `v2_infer.py`, `v2_recto.py`, `dense_lock.py`):
  1. Render a 129-layer slab of the mesh.
  2. Run Qual's AFV v2 fibre model on it (`Qualzz20/afv_fiber_9um_v2`).
  3. Per pixel, find the depth of the horizontal-fibre peak within ±6 voxels of the surface, giving the recto layer.
  4. Per cell, take the median of those depths and move the cell along its normal to it, after outlier rejection (> 3 voxels from
     the local 7×7 median), filling, and smoothing (4 cells).
  - 67% of cells had a clear recto peak; shifts ran from −2.9 to +3.4 voxels (5th–95th percentile). A ±16-voxel version was also
    made, but it hops between wraps and was not used.
- **Whole-sheet re-flatten** (`reflatten.py`): ARAP from the mesh's 3D geometry plus straight AFV v2 fibre constraints (on-sheet tolerance
  8 voxels), resampled to a regular grid at 10 voxels per cell.
- **Infill** (`grow_infill.py`). Holes and seam gaps up to 4,000 cells were filled with the same tracer, in resume mode:
  1. Each hole is cropped with a margin and resume-grown on m7, with the generations capped to the hole's radius.
  2. The tracer's own offset, measured on the rim around the hole, is removed, so the tracer gives the shape inside the hole,
     anchored to our sheet.
  3. Hole cells start at a harmonic interpolation of the rim and move along their normals to the tracer's shape. Cells the tracer did
     not reach keep the harmonic position.
  - Areas the user had masked out were never refilled.
  - Test: holes punched into good sheet, then filled. Median error against the true surface was 1.98 voxels with the tracer
    (90th percentile 5.79), against 2.25 voxels (6.81) for harmonic interpolation alone.
- **Final hand mask:** applied with the mask painter, giving the mesh in `mesh/`.

### 4. Ink

- **Render.** The mesh was rendered at full resolution, 36 layers, layer 18 = the surface (`vc_render_tifxyz`, `--num-slices 36`).
- **No fine-tuned or self-trained models are used.** Two released models:
  - **reader-v3** (DomRusso2/reader-v3, original weights). Windows 6, 7, 8, 9: 17 layers each, starting at that layer, read in the
    reversed layer order (`--direction reverse`). Inference: `vesuvius.ink_detection.inference.infer`, 0.5 overlap, Hann blending (`ink.sh`).
  - **Studio soft-loss** (`priyankaranke/vesuvius-studio-multiscroll-cpt`, release `studio-softloss-20261023`, EMA weights,
    SHA-256 `96b32628…`). 16 planes in Studio's depth order, i.e. from the surface + 8 down to the surface − 7, as in its README
    (planes 23 → 8 of a 31-layer render). Two placements, planes 24 → 9 and 26 → 11 of our render. Released `inference.py`,
    `--stride 64 --blend hann`, bf16 (`studio_run.sh`).
- **Composite** (`submission_build.py`, `vs_combos.py`):
  1. Each window or placement is stretched from its median to its 99.5th percentile and clipped to 0–1.
  2. reader-v3 = mean of its four windows; Studio = mean of its two placements.
  3. Composite = mean of the two models.
  4. Stretched from its 1st to 99.5th percentile over the mesh, then local contrast (CLAHE, clip limit 2.0, tiles of about 400 px).
  - This mean was chosen by eye from 14 combinations of the two models: means, weighted means, geometric mean, product, min, max,
    z-score mean and gated sums.
- **Overlay:** solid yellow, alpha = clip((ink − 0.25) / 0.5, 0, 1) × 0.9, over the CT.
- **CT normalisation** (all images): the projected render values are stretched from their 1st to 99.7th percentile, then given local
  contrast (CLAHE, clip limit 2.0, tiles of about 200 px).

## Limits

- Parts of the surface are compressed, and some regions near seams may sit one wrap off. Per-piece skip checks showed offsets of 3–7
  voxels at several seams. Pieces that clearly failed were rejected, but seams were not individually confirmed in CT cross-sections.
- No letters are labelled in this submission.
