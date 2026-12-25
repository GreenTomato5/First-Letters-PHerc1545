# apply_mask.py SEG MASK.png OUT_SEG : cut the painted (red) parts out of a tifxyz.
# MASK.png is in reading orientation (rot90(render, -1)) at half the scale-1 render resolution, as saved by the mask painter.
# A grid cell is cut when more than half of its pixels are painted. Writes OUT_SEG (x/y/z = -1 where cut) and OUT_SEG/cut_mask.png.
import sys, os, json, shutil, numpy as np, tifffile
from PIL import Image
seg, mp, out = sys.argv[1:4]
X = [tifffile.imread(f'{seg}/{c}.tif') for c in 'xyz']; H, W = X[0].shape
m = json.load(open(f'{seg}/meta.json')); p = round(1 / m['scale'][0])           # render px per grid cell (scale 0.1 -> 10)
a = np.asarray(Image.open(mp).convert('RGBA'))[..., 3] > 127                   # painted = opaque
a = np.rot90(a, 1)                                                               # back to render orientation (rows, cols)
f = a.shape[0] / (H * p)                                                         # mask px per render px (0.5)
rr = (np.arange(H)[:, None] * p + p / 2) * f; cc = (np.arange(W)[None, :] * p + p / 2) * f
from scipy.ndimage import uniform_filter
k = max(1, int(round(p * f))); frac = uniform_filter(a.astype(np.float32), k)
cut = frac[np.clip(rr.astype(int), 0, a.shape[0] - 1), np.clip(cc.astype(int), 0, a.shape[1] - 1)] > 0.5
os.makedirs(out, exist_ok=True)
for c, x in zip('xyz', X): tifffile.imwrite(f'{out}/{c}.tif', np.where(cut, -1, x).astype(np.float32))
nm = os.path.basename(out.rstrip('/')); m.update(uuid=nm, name=nm, user_mask=dict(src=seg, mask=os.path.abspath(mp)))
for k_ in ('area_cm2', 'area_vx2', 'bbox'): m.pop(k_, None)
json.dump(m, open(f'{out}/meta.json', 'w'), indent=1); shutil.copy(mp, f'{out}/cut_mask.png')
v = X[0] > 0; cell = (9.362e-4 / m['scale'][0]) ** 2
print(nm, 'cut', round(float((cut & v).sum() * cell), 2), 'cm2 of', round(float(v.sum() * cell), 2))
