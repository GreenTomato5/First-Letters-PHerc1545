# dense_lock.py SEG DEPTH.npy SLAB.zarr OUT_SEG VIEW.jpg [MAXDEV=4] [SIG=1.0] [CLIP=12]
# Move a tifxyz (any scale; 1/scale render px per cell) onto the recto layer from v2_recto.py (depth along n = cross(d/dcol, d/drow),
# same as the render layers). Per cell median of pixel depths (>= 20% pixels with a clear peak); reject cells > MAXDEV from the 7x7
# local median; fill by normalised Gaussian; smooth SIG cells; clip. X' = X + d n.
# VIEW: before (slab surface) | after (slab at the locked depth), both mean of 5 layers, gentle percentile stretch, reading orientation.
import sys, os, json, numpy as np, tifffile, zarr, cv2
from scipy.ndimage import generic_filter, gaussian_filter
seg, df, slab, out, vjpg = sys.argv[1:6]; MD = float(sys.argv[6]) if len(sys.argv) > 6 else 4; SG = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
CL = float(sys.argv[8]) if len(sys.argv) > 8 else 12
X = np.stack([tifffile.imread(f'{seg}/{c}.tif') for c in 'xyz'], -1).astype(np.float64); V = X[..., 0] > 0; H, W = V.shape
mt = json.load(open(f'{seg}/meta.json')); p = int(round(1 / mt['scale'][0]))
D = np.load(df).astype(np.float32); Dp = np.full((H * p, W * p), np.nan, np.float32); h_, w_ = min(D.shape[0], H * p), min(D.shape[1], W * p); Dp[:h_, :w_] = D[:h_, :w_]
B = Dp.reshape(H, p, W, p).transpose(0, 2, 1, 3).reshape(H, W, p * p); cnt = np.isfinite(B).sum(-1); ok = (cnt >= 0.2 * p * p) & V
Dg = np.full((H, W), np.nan, np.float32); Dg[ok] = np.nanmedian(B[ok], -1)
med = generic_filter(Dg, lambda a: np.nanmedian(a) if np.isfinite(a).any() else np.nan, size=7, mode='nearest')
good = np.isfinite(Dg) & (np.abs(Dg - med) <= MD)
num = gaussian_filter(np.where(good, Dg, 0), 3); den = gaussian_filter(good.astype(np.float32), 3); F = np.where(good, Dg, num / np.maximum(den, 1e-6))
F = np.where(den > 0.02, F, 0); F = np.clip(gaussian_filter(F, SG), -CL, CL).astype(np.float32)
n = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)); n = np.nan_to_num(n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9))
Y = np.where(V[..., None], X + F[..., None] * n, -1)
os.makedirs(out, exist_ok=True)
for ci, c in enumerate('xyz'): tifffile.imwrite(f'{out}/{c}.tif', Y[..., ci].astype(np.float32))
nm = os.path.basename(out); mt.update(uuid=nm, name=nm, dense_lock=dict(src=seg, depth=df, maxdev=MD, sig=SG, clip=CL))
for k in ('area_cm2', 'area_vx2', 'bbox'): mt.pop(k, None)
json.dump(mt, open(f'{out}/meta.json', 'w'), indent=1)
# view
S = zarr.open(slab, mode='r')['0']; L, R, C = S.shape; c0 = L // 2
Fp = cv2.resize(F, (C, R), interpolation=cv2.INTER_LINEAR); bef = np.zeros((R, C), np.float32); aft = np.zeros((R, C), np.float32)
for r in range(0, R, 256):
    r1 = min(R, r + 256); blk = np.asarray(S[:, r:r1, :]).astype(np.float32); bef[r:r1] = blk[c0 - 2:c0 + 3].mean(0)
    for k in range(-2, 3):
        Lf = np.clip(c0 + Fp[r:r1] + k, 0, L - 1.001); l0 = np.floor(Lf).astype(int); fr = Lf - l0
        aft[r:r1] += (np.take_along_axis(blk, l0[None], 0)[0] * (1 - fr) + np.take_along_axis(blk, (l0 + 1)[None], 0)[0] * fr) / 5
v = bef > 0
def g(a):
    lo, hi = np.percentile(a[v], [0.5, 99.5]); o = (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8); o[~v] = 0; return np.rot90(o, -1)
gap = np.zeros((g(bef).shape[0], 20), np.uint8)
cv2.imwrite(vjpg, np.hstack([g(bef), gap, g(aft)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(json.dumps(dict(piece=nm, cells_with_recto=round(float(ok.sum() / max(V.sum(), 1)), 3), rejected=int((ok & ~good).sum()),
                      shift_p5_50_95=np.round(np.percentile(F[V], [5, 50, 95]), 2).tolist())), flush=True)
