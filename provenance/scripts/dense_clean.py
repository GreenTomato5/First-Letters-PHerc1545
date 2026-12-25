# dense_clean.py SEG CT.zarr SHEET OUT VIEW.jpg [THR=0.50]
# Clean a dense (scale 0.2) grow: papyrus-texture score on sliding 160-vox tiles of its CT render (same score as texture_score.py,
# stride 40 vox), drop cells below THR and cells on another wrap of SHEET (lateral < 25 vox, |normal offset| >= 12), open, keep the
# largest part, then rotate the grid in-plane so world z increases along +cols (like dfit_base; Qual's v2 expects the scroll axis
# along render cols). Writes tifxyz OUT and a view: CT with removed parts tinted red (reading orientation).
import sys, os, json, numpy as np, tifffile, zarr, cv2
from scipy.ndimage import label, binary_opening, binary_closing, binary_fill_holes, map_coordinates
from scipy.spatial import cKDTree
seg, ctz, sheet, out, vjpg = sys.argv[1:6]; thr = float(sys.argv[6]) if len(sys.argv) > 6 else 0.50
X = np.stack([tifffile.imread(f'{seg}/{c}.tif') for c in 'xyz'], -1).astype(np.float64); V = X[..., 0] > 0; H, W = V.shape
mt = json.load(open(f'{seg}/meta.json')); sc = mt['scale'][0]; cell = (9.362e-4 / sc) ** 2
# 1. texture map
a = zarr.open(ctz, mode='r')['0']; n = a.shape[0]; m = np.asarray(a[n // 2 - 2:n // 2 + 3]).astype(np.float32).mean(0); Hm, Wm = m.shape
vpp = (Wm / W * sc) ** -1 if False else 1 / (sc * Wm / W)   # vox per render px
T = int(round(160 / vpp)); T += T % 2; st = max(2, T // 4)
fy = np.fft.fftfreq(T)[:, None]; fx = np.fft.fftfreq(T)[None, :]; r = np.hypot(fy, fx) / vpp
band = (r > 1 / 60) & (r < 1 / 6); ang = (np.degrees(np.arctan2(fy, fx)) % 180)[band]; bins = np.arange(0, 181, 4)
win = np.hanning(T)[:, None] * np.hanning(T)[None, :]
ys = list(range(0, Hm - T + 1, st)); xs = list(range(0, Wm - T + 1, st)); S = np.zeros((len(ys), len(xs)), np.float32)
for i, y in enumerate(ys):
    for j, x in enumerate(xs):
        t = m[y:y + T, x:x + T]; v = t > 0
        if v.mean() < 0.6: continue
        t = np.where(v, t, t[v].mean()); t = (t - t.mean()) * win; e = (np.abs(np.fft.fft2(t)) ** 2)[band]
        h, _ = np.histogram(ang, bins, weights=e); h = np.convolve(np.r_[h[-3:], h, h[:3]], np.ones(3) / 3, 'same')[3:-3]
        k = int(np.argmax(h)); nb = len(h); idx = lambda c: [(c + d) % nb for d in range(-3, 4)]
        S[i, j] = (h[idx(k)].sum() + h[idx(k + nb // 2)].sum()) / max(h.sum(), 1e-9)
Sr = np.zeros((Hm, Wm), np.float32); big = cv2.resize(S, (len(xs) * st, len(ys) * st), interpolation=cv2.INTER_LINEAR)
o = T // 2 - st // 2; hh, ww = min(big.shape[0], Hm - o), min(big.shape[1], Wm - o)
Sr = cv2.copyMakeBorder(big[:hh, :ww], o, Hm - o - hh, o, Wm - o - ww, cv2.BORDER_REPLICATE)   # edges take the nearest tile's score
np.save(vjpg.replace('.jpg', '_tex.npy'), S)
Sg = cv2.resize(Sr, (W, H), interpolation=cv2.INTER_AREA)
# 2. other wrap of SHEET
def normals(X):
    n = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)); return np.nan_to_num(n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9))
cache = f'/workspace/cache_sheet/{os.path.basename(sheet.rstrip("/"))}_{int(os.path.getmtime(sheet + "/x.tif"))}.npz'   # base points + normals, computed once per base
if os.path.exists(cache):
    z_ = np.load(cache); SP, SN = z_['SP'], z_['SN']
else:
    SX = np.stack([tifffile.imread(f'{sheet}/{c}.tif') for c in 'xyz'], -1).astype(np.float64); SV = SX[..., 0] > 0
    SN = normals(SX)[SV]; SP = SX[SV]; os.makedirs(os.path.dirname(cache), exist_ok=True); np.savez(cache + '.tmp.npz', SP=SP, SN=SN); os.replace(cache + '.tmp.npz', cache)
P = X[V]; dd, kk = cKDTree(SP).query(P, distance_upper_bound=200); ok = np.isfinite(dd); kk = np.minimum(kk, len(SP) - 1)
off = np.where(ok, np.einsum('ij,ij->i', P - SP[kk], SN[kk]), 1e9); lat = np.where(ok, np.sqrt(np.maximum(np.where(ok, dd, 0) ** 2 - off ** 2, 0)), 1e9)
wrap = np.zeros_like(V); wrap[V] = (lat < 25) & (np.abs(off) >= 12); contact = np.zeros_like(V); contact[V] = (lat < 15) & (np.abs(off) < 6)
# handedness vs SHEET: grows can come out mirrored (normal = cross(d/dcol, d/drow) pointing the other way); flatten_join's own
# flip of a mirrored piece folds the mesh, so un-mirror here (flip rows, keeping z along +cols) when the normals disagree
near = ok & (lat < 40); agree = float(np.median(np.einsum('ij,ij->i', normals(X)[V][near], SN[kk[near]]))) if near.sum() > 20 else 1.0
mirror = agree < 0
# 3. keep mask
K = binary_opening(V & (Sg >= thr) & ~wrap, np.ones((5, 5))); lab, nl = label(K); sz = np.bincount(lab.ravel()); sz[0] = 0
K = (lab == np.argmax(sz)) if nl else K; K = binary_fill_holes(binary_closing(K, np.ones((3, 3)))) & V
# view (before rotation)
g = m.copy(); v = g > 0; lo, hi = np.percentile(g[v], [0.5, 99.5]); g = np.clip((g - lo) / (hi - lo), 0, 1) * 255; g[~v] = 0
Km = cv2.resize(K.astype(np.uint8), (Wm, Hm), interpolation=cv2.INTER_NEAREST) > 0; im = np.dstack([g, g, g]).astype(np.float32)
rm = v & ~Km; im[rm] = im[rm] * 0.55 + np.array([0, 0, 255]) * 0.45
cv2.imwrite(vjpg, np.rot90(im.astype(np.uint8), -1), [cv2.IMWRITE_JPEG_QUALITY, 88])
# 4. rotate so z grows along +cols (rotation only: keeps the normal's sign)
gz = np.stack([np.gradient(np.where(V, X[..., 2], np.nan), axis=1), np.gradient(np.where(V, X[..., 2], np.nan), axis=0)], -1)[K]
gv = np.nanmedian(gz, 0); gv = gv / np.linalg.norm(gv); gp = np.array([-gv[1], gv[0]])
rr, cc = np.nonzero(K); c0 = np.array([cc.mean(), rr.mean()]); q = np.stack([cc, rr], -1) - c0
u, w = q @ gv, q @ gp; u0, w0 = u.min() - 1, w.min() - 1; Wo, Ho = int(u.max() - u0) + 3, int(w.max() - w0) + 3
U, Wg = np.meshgrid(np.arange(Wo) + u0, np.arange(Ho) + w0); ic = c0[0] + U * gv[0] + Wg * gp[0]; ir = c0[1] + U * gv[1] + Wg * gp[1]
Kw = map_coordinates(K.astype(np.float32), [ir, ic], order=1, cval=0); val = Kw > 0.999
os.makedirs(out, exist_ok=True)
for ci, c in enumerate('xyz'):
    a_ = map_coordinates(np.where(K, X[..., ci], 0), [ir, ic], order=1, cval=0) / np.maximum(Kw, 1e-6)
    o_ = np.where(val, a_, -1).astype(np.float32); tifffile.imwrite(f'{out}/{c}.tif', o_[::-1] if mirror else o_)
nm = os.path.basename(out); mt.update(uuid=nm, name=nm, dense_clean=dict(src=seg, tex_thr=thr, unmirrored=bool(mirror), normal_agree=round(agree, 2), rot_deg=round(float(np.degrees(np.arctan2(gv[1], gv[0]))), 1)))
for k in ('area_cm2', 'area_vx2', 'bbox'): mt.pop(k, None)
json.dump(mt, open(f'{out}/meta.json', 'w'), indent=1)
print(json.dumps(dict(piece=nm, grown_cm2=round(float(V.sum() * cell), 2), kept_cm2=round(float(K.sum() * cell), 2), contact_kept_cm2=round(float((K & contact).sum() * cell), 2),
                      new_kept_cm2=round(float((K & ~contact & ~wrap).sum() * cell), 2), tex_tile_px=T, rot_deg=mt['dense_clean']['rot_deg'], unmirrored=bool(mirror))), flush=True)
