# piece_views.py BASE FINAL FINAL_CT11.zarr OUTTAG J1 J2 ... : per-piece before/after views from ONE render (the final result's CT).
# A final cell belongs to the first chain step (BASE = 0, then J1..Jn) whose tifxyz has a point within 15 vox (3D) of it.
# Writes views/<Jk>_added.jpg (final CT, piece k green + outline, other new pieces faint blue, "before" = BASE view on the left)
# and views/<OUTTAG>_pieces.jpg (all pieces coloured and numbered). Prints the added cm2 per piece. No rendering.
import sys, numpy as np, tifffile, zarr, cv2
from scipy.spatial import cKDTree
base, final, ctz, ot = sys.argv[1:5]; J = sys.argv[5:]; P = '/workspace/patches'; V = '/workspace/views'
rd = lambda s: np.stack([tifffile.imread(f'{P}/{s}/{c}.tif') for c in 'xyz'], -1).astype(np.float32)
F = rd(final); vf = F[..., 0] > 0; pts = F[vf]; own = np.full(len(pts), -1, np.int32)
for k, s in enumerate([base] + J):
    todo = np.flatnonzero(own < 0)
    if not len(todo): break
    X = rd(s); d, _ = cKDTree(X[X[..., 0] > 0]).query(pts[todo], distance_upper_bound=15); own[todo[np.isfinite(d)]] = k
O = np.full(vf.shape, -1, np.int32); O[vf] = own; cell = (9.362e-4 / 0.1) ** 2
for k, s in enumerate(J, 1): print(f'{s} added cm2 {(O == k).sum() * cell:.2f}', flush=True)
print(f'total added cm2 {((O > 0)).sum() * cell:.2f}  unassigned {(vf & (O < 0)).sum() * cell:.2f}', flush=True)
a = zarr.open(ctz, mode='r')['0']; m = np.asarray(a[3:8]).astype(np.float32).mean(0); v = m > 0
lo, hi = np.percentile(m[v], [0.5, 99.5]); g = (np.clip((m - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8); g[~v] = 0
Om = cv2.resize(O.astype(np.float32), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int32)
G = np.dstack([g, g, g]).astype(np.float32); lw = max(3, m.shape[1] // 1200); h = 2400
o = cv2.imread(f'{V}/{base}.jpg'); Lb = cv2.resize(o, (int(o.shape[1] * h / o.shape[0]), h)) if o is not None else None
def tint(im, mask, col, a):
    im[mask & v] = im[mask & v] * (1 - a) + np.array(col) * a
for k, s in enumerate(J, 1):
    im = G.copy(); tint(im, (Om > 0) & (Om != k), (230, 140, 60), 0.25); pk = (Om == k) & v; tint(im, pk, (60, 220, 60), 0.4); im = im.astype(np.uint8)
    cs, _ = cv2.findContours(pk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (40, 255, 40), lw)
    im = np.ascontiguousarray(np.rot90(im, -1)); R_ = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h), interpolation=cv2.INTER_AREA)
    cv2.putText(R_, f'{s}: green = this piece ({(O == k).sum() * cell:.2f} cm2), blue = other new pieces', (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 5)
    if Lb is not None:
        L_ = Lb.copy(); cv2.putText(L_, f'before: {base}', (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 255, 255), 5); R_ = np.hstack([L_, np.zeros((h, 40, 3), np.uint8), R_])
    cv2.imwrite(f'{V}/{s}_added.jpg', R_, [cv2.IMWRITE_JPEG_QUALITY, 88])
im = G.copy(); rng = np.random.default_rng(1); cols = [tuple(int(c) for c in rng.integers(60, 255, 3)) for _ in J]
for k in range(1, len(J) + 1): tint(im, Om == k, cols[k - 1], 0.45)
im = np.ascontiguousarray(np.rot90(im.astype(np.uint8), -1)); Or = np.rot90(Om, -1)
for k in range(1, len(J) + 1):
    yy, xx = np.nonzero(Or == k)
    if len(yy): cv2.putText(im, J[k - 1].split('_j')[-1], (int(xx.mean()) - 20, int(yy.mean()) + 20), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 255), 6)
cv2.imwrite(f'{V}/{ot}_pieces.jpg', cv2.resize(im, (4500, int(im.shape[0] * 4500 / im.shape[1]))), [cv2.IMWRITE_JPEG_QUALITY, 88])
print('PIECE_VIEWS_DONE', flush=True)
