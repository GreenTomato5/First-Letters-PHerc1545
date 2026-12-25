#!/usr/bin/env python3
"""make_readme_images.py --render RENDER36 [--out ../images]
README images (not part of the submission):
  images/papyrus_render.png       whole submitted mesh as a papyrus sheet: CT mean of render layers 14-22, smoothed and mapped to
                                  papyrus tones, the submitted ink map in black ink on top; reading orientation
  images/papyrus_render_small.jpg 2400 px wide copy
  images/reading_line_papyrus.png    the line ] πάθη ψυχῆϲ̣ ..ρ[ of the later surface (reading/), same styling
  images/reading_line_ink.png        the same line, ink map only, black on white
  images/later_surface_papyrus.jpg  the whole later surface, same styling (needs --later-ink / --later-ct)
Inputs: ../submission/ (ink map), RENDER36 (render of the submitted mesh), ../reading/line_ink.tif and line_ct.tif."""
import argparse, os, numpy as np, tifffile, zarr, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser(); ap.add_argument('--render', required=True); ap.add_argument('--out', default=os.path.join(ROOT, 'images'))
ap.add_argument('--later-ink', default=None, help='final prediction of the later surface on its mesh grid (float 0-1)'); ap.add_argument('--later-ct', default=None, help='CT max of render layers 8-18 of the later surface (uint8, same grid)'); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
DARK, LIGHT, INK = np.array([52, 36, 22], np.float32), np.array([228, 205, 160], np.float32), np.array([24, 17, 12], np.float32)   # RGB

def papyrus(ct8, ink01, valid):
    """ct8: uint8 CT, ink01: ink alpha 0..1, valid: mesh mask -> RGBA uint8. Papyrus tone = smoothed, low-contrast CT (no grain)."""
    c = ct8.astype(np.float32); v = valid & (c > 0); lo, hi = np.percentile(c[v], [2, 98])
    n = np.clip((c - lo) / max(hi - lo, 1e-6), 0, 1); n[~v] = 0.5
    n = cv2.GaussianBlur(n, (0, 0), 1.6)                                           # remove voxel grain, keep fibres
    t = np.clip(0.62 + 0.32 * (n - 0.5), 0, 1)                                     # gentle contrast around a light papyrus tone
    rgb = DARK + (LIGHT - DARK) * t[..., None]
    al = np.clip(ink01, 0, 1)[..., None]
    rgb = rgb * (1 - al) + INK * al
    out = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), (valid * 255).astype(np.uint8)])
    out[~valid, :3] = 0; return out

def save_rgba(path, rgba): cv2.imwrite(path, cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))

# 1. submitted mesh (PHerc1545_text_surface_02)
r = zarr.open(a.render, mode='r'); r = r['0'] if hasattr(r, 'keys') else r
acc = np.zeros(r.shape[1:], np.float32)
for k in range(14, 23): acc += np.asarray(r[k])                                  # mean of layers 14-22 (surface +-4): smooth papyrus tone
m = acc > 0; g = np.clip(acc / 9, 0, 255).astype(np.uint8)
C = tifffile.imread(os.path.join(ROOT, 'submission', 'supplemental', 'ink_mean_v3_studio.tif')).astype(np.float32) / 255
al = np.clip((C - 0.25) / 0.5, 0, 1) * 0.92                                        # same alpha ramp as the submission overlay
rot = lambda x: np.ascontiguousarray(np.rot90(x, -1))
P = papyrus(rot(g), rot(al), rot(m))
ys, xs = np.nonzero(P[..., 3]); P = P[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
save_rgba(os.path.join(a.out, 'papyrus_render.png'), P)
s = 2400 / P.shape[1]; small = cv2.resize(P, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
bg = np.full(small.shape[:2] + (3,), 255, np.float32); al2 = small[..., 3:4].astype(np.float32) / 255
cv2.imwrite(os.path.join(a.out, 'papyrus_render_small.jpg'), cv2.cvtColor((small[..., :3] * al2 + bg * (1 - al2)).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
print('papyrus render', P.shape, flush=True)

# 2. the reading line (later surface, reading/)
SR = os.path.join(ROOT, 'reading')
F = tifffile.imread(os.path.join(SR, 'line_ink.tif')).astype(np.float32); ctl = tifffile.imread(os.path.join(SR, 'line_ct.tif'))
v = ctl > 0
save_rgba(os.path.join(a.out, 'reading_line_papyrus.png'), papyrus(ctl, F * 0.95, v))
ink = ((1 - np.clip(F, 0, 1)) * 255).astype(np.uint8); ink[~v] = 255
cv2.imwrite(os.path.join(a.out, 'reading_line_ink.png'), ink)
print('reading line', F.shape, flush=True)

# 3. the whole later surface (optional: its full-size ink and CT are not in this repository)
if a.later_ink and a.later_ct:
    F = tifffile.imread(a.later_ink).astype(np.float32); ctl = tifffile.imread(a.later_ct)
    v = ctl > 0; P = papyrus(rot(ctl), rot(np.clip(F, 0, 1) * 0.92), rot(v))
    ys, xs = np.nonzero(P[..., 3]); P = P[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    al2 = P[..., 3:4].astype(np.float32) / 255; flat = (P[..., :3] * al2 + 255 * (1 - al2)).astype(np.uint8)
    cv2.imwrite(os.path.join(a.out, 'later_surface_papyrus.jpg'), cv2.cvtColor(flat, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    s_ = 2400 / flat.shape[1]; cv2.imwrite(os.path.join(a.out, 'later_surface_papyrus_small.jpg'), cv2.cvtColor(cv2.resize(flat, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print('later surface', flat.shape, flush=True)
