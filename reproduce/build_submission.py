# build_submission.py --render R --v3 DIR --studio DIR --out OUT
# Identical image math to provenance/scripts/submission_build.py (the script that built the submission, which read
# everything from /workspace/q6_<SEG>/); only the input/output paths are arguments here:
#   --render  render36.zarr of the mesh (36 layers, layer 18 = surface)
#   --v3      folder with reader-v3 window maps v3_s6.tif .. v3_s9.tif
#   --studio  folder with Studio maps studio_t24.tif, studio_t26.tif
#   --out     output folder (gets PHerc1545_text_surface_02.png and supplemental/)
# recipe: full-resolution submission images for SEG (the recto-fitted final), approved recipe "mean":
#   V = reader-v3, windows 6-9 (17 layers each, render36, direction reverse), each window median->0 / p99.5->1, averaged
#   S = Studio soft-loss (studio-softloss-20261023 EMA), depth placements t24 and t26 (16 planes, top..top-15), each median->0 / p99.5->1, averaged
#   C = (V + S) / 2 -> stretch p1..p99.5 over the mesh -> CLAHE (clipLimit 2.0, tiles W/400 x H/400)
#   overlay: solid yellow (BGR 0,230,255), alpha = clip((C - 0.25) / 0.5, 0, 1) * 0.9, over CT = max of render36 layers 8-18
#            (p1..p99.7 stretch + CLAHE clipLimit 2.0, tiles W/200 x H/200). Reading orientation = rot90(render, -1). 1 cm bar.
import sys, os, numpy as np, tifffile, zarr, cv2
import argparse
ap = argparse.ArgumentParser(); ap.add_argument('--render', required=True); ap.add_argument('--v3', required=True); ap.add_argument('--studio', required=True); ap.add_argument('--out', required=True); A = ap.parse_args()
out = A.out; os.makedirs(f'{out}/supplemental', exist_ok=True)
PX_PER_CM = 10000 / 9.362
def nrm(a):
    m = a > 0; v = a[m]; lo, hi = np.median(v), np.percentile(v, 99.5); return np.where(m, np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1), 0).astype(np.float32)
mask = tifffile.imread(f'{A.v3}/v3_s6.tif') > 0
V = np.mean([nrm(tifffile.imread(f'{A.v3}/v3_s{w}.tif').astype(np.float32)) for w in (6, 7, 8, 9)], 0)
S = np.mean([nrm(tifffile.imread(f'{A.studio}/studio_t{t}.tif').astype(np.float32)) for t in (24, 26)], 0)
H, W = V.shape
def stretch(A):
    v = A[mask]; lo, hi = np.percentile(v, [1, 99.5]); s = np.clip((A - lo) / max(hi - lo, 1e-6), 0, 1); s[~mask] = 0
    img = (s * 255).astype(np.uint8); img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(max(1, W // 400), max(1, H // 400))).apply(img); img[~mask] = 0; return img
r = render = zarr.open(A.render, mode='r')['0']
def ctproj(fn, l0, l1):
    a = np.asarray(r[l0:l1]).astype(np.float32); c = fn(a); m = c > 0; lo, hi = np.percentile(c[m], [1, 99.7])
    g = (np.clip((c - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8); g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(max(1, W // 200), max(1, H // 200))).apply(g); g[~m] = 0; return g
rot = lambda a: np.ascontiguousarray(np.rot90(a, -1))
def bar(img, white_bg=False):
    img = img.copy(); h = img.shape[0]; L = int(round(PX_PER_CM)); x0, y0 = 120, h - 160; col = (0, 0, 0) if white_bg else (255, 255, 255)
    cv2.rectangle(img, (x0, y0), (x0 + L, y0 + 28), col, -1); cv2.putText(img, '1 cm', (x0, y0 - 30), cv2.FONT_HERSHEY_SIMPLEX, 3.0, col, 6); return img
C = stretch(0.5 * (V + S)); ctm = ctproj(lambda a: a.max(0), 8, 19); ctmean = ctproj(lambda a: a.mean(0), 6, 23)
al = np.clip((C.astype(np.float32) / 255 - 0.25) / 0.5, 0, 1)[..., None] * 0.9
ov = (np.dstack([ctm] * 3) * (1 - al) + np.array([0, 230, 255], np.float32) * al).astype(np.uint8); ov[ctm == 0] = 0
name = 'PHerc1545_text_surface_02'
cv2.imwrite(f'{out}/{name}.png', bar(rot(ov)))
gray = lambda g: cv2.cvtColor(rot(g), cv2.COLOR_GRAY2BGR)
cv2.imwrite(f'{out}/supplemental/01_ink_mean_v3_studio_1cm.png', bar(gray(C)))
cv2.imwrite(f'{out}/supplemental/02_reader-v3_mean_w6-9_1cm.png', bar(gray(stretch(V))))
cv2.imwrite(f'{out}/supplemental/02b_studio_mean_t24-26_1cm.png', bar(gray(stretch(S))))
cv2.imwrite(f'{out}/supplemental/04_CT_max8-18_1cm.png', bar(gray(ctm)))
cv2.imwrite(f'{out}/supplemental/04b_CT_mean6-22_1cm.png', bar(gray(ctmean)))
def sheet(maps, labels, path):
    tl = []
    for A, lb in zip(maps, labels):
        t = cv2.resize(gray(stretch(A)), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA); cv2.putText(t, lb, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 220, 255), 5); tl.append(t)
    while len(tl) % 3: tl.append(np.zeros_like(tl[0]))
    cv2.imwrite(path, np.vstack([np.hstack(tl[i:i + 3]) for i in range(0, len(tl), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
sheet([nrm(tifffile.imread(f'{A.v3}/v3_s{w}.tif').astype(np.float32)) for w in (6, 7, 8, 9)], [f'reader-v3 window {w} (layers {w}-{w + 16})' for w in (6, 7, 8, 9)], f'{out}/supplemental/03_reader-v3_each_window.jpg')
sheet([nrm(tifffile.imread(f'{A.studio}/studio_t{t}.tif').astype(np.float32)) for t in (24, 26)], [f'Studio planes {t}..{t - 15}' for t in (24, 26)], f'{out}/supplemental/03b_studio_each_depth.jpg')
tifffile.imwrite(f'{out}/supplemental/ink_mean_v3_studio.tif', C); np.save(f'{out}/supplemental/ink_mean_v3_studio.npy', C)
print('SUBMISSION_IMAGES_DONE', H, W, flush=True)
