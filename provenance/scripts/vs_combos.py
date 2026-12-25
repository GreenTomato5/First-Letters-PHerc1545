# vs_combos.py SEG OUTNAME : two-model composites on one segment (the recto-fitted surface): V = reader-v3 mean of windows 6-9,
# S = Studio soft-loss mean of the depth placements given in STUDIO_T (default 26,28). Both normalised median -> 0, p99.5 -> 1, clipped.
# Also a panel of Studio at every available depth (studio_t*.tif) to pick the best placement.
# Combos: v3 | studio | mean | w73 (0.7V+0.3S) | w37 | geo (sqrt VS) | product (VS) | min | max | zmean | gateV_S (V where S>0.25,
# else 0.3V) | gateS_V | agree (mean where both > 0.25, else 0.2 mean) | v3dom (V + 0.5 S where V > 0.2)
# Writes views/OUTNAME_<combo>.jpg (white ink on black, reading orientation, 4500 tall), OUTNAME_panel.jpg, OUTNAME_studio_depths.jpg,
# OUTNAME_<combo>_overlay.jpg for every combo (solid yellow over CT max of render36 layers 8-18; yellow starts at OV_LO, default 0.35), q6_SEG/OUTNAME_<combo>.tif.
import sys, os, glob, numpy as np, tifffile, zarr, cv2
seg, out = sys.argv[1:3]; q = f'/workspace/q6_{seg}'; T = [int(t) for t in os.environ.get('STUDIO_T', '26,28').split(',')]
def nrm(a):
    m = a > 0; v = a[m]; lo, hi = np.median(v), np.percentile(v, 99.5); return np.where(m, np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1), 0).astype(np.float32)
V = np.mean([nrm(tifffile.imread(f'{q}/v3_s{w}.tif').astype(np.float32)) for w in (6, 7, 8, 9)], 0); mask = tifffile.imread(f'{q}/v3_s6.tif') > 0
SD = {int(os.path.basename(f)[8:-4]): nrm(tifffile.imread(f).astype(np.float32)) for f in sorted(glob.glob(f'{q}/studio_t*.tif'))}
S = np.mean([SD[t] for t in T if t in SD], 0); H, W = V.shape
def zs(a): v = a[mask]; return (a - v.mean()) / max(v.std(), 1e-6)
C = {'v3': V, 'studio': S, 'mean': 0.5 * (V + S), 'w73': 0.7 * V + 0.3 * S, 'w37': 0.3 * V + 0.7 * S, 'geo': np.sqrt(V * S), 'product': V * S,
     'min': np.minimum(V, S), 'max': np.maximum(V, S), 'zmean': 0.5 * (zs(V) + zs(S)), 'gateV_S': np.where(S > 0.25, V, 0.3 * V),
     'gateS_V': np.where(V > 0.25, S, 0.3 * S), 'agree': np.where((V > 0.25) & (S > 0.25), 0.5 * (V + S), 0.1 * (V + S)), 'v3dom': V + 0.5 * S * (V > 0.2)}
ct = np.asarray(zarr.open(f'{q}/render36.zarr', mode='r')['0'][8:19]).max(0).astype(np.float32); cm = ct > 0
lo, hi = np.percentile(ct[cm], [1, 99.7]); ctn = (np.clip((ct - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
ctn = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(max(1, W // 200), max(1, H // 200))).apply(ctn)
rot = lambda a: np.ascontiguousarray(np.rot90(a, -1)); sc = 4500 / W
def render(A):
    v = A[mask]; lo, hi = np.percentile(v, [1, 99.5]); s = np.clip((A - lo) / max(hi - lo, 1e-6), 0, 1); s[~mask] = 0
    img = (s * 255).astype(np.uint8); img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(max(1, W // 400), max(1, H // 400))).apply(img); img[~mask] = 0; return img
def tile(big, label):
    t = cv2.cvtColor(cv2.resize(big, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR); cv2.putText(t, label, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 220, 255), 4); return t
def grid(tiles, ncol):
    h = min(t.shape[0] for t in tiles); w = min(t.shape[1] for t in tiles); tiles = [t[:h, :w] for t in tiles]
    while len(tiles) % ncol: tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + ncol]) for i in range(0, len(tiles), ncol)])
tiles = []
for nm, A in C.items():
    img = render(A); big = cv2.resize(rot(img), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    cv2.imwrite(f'/workspace/views/{out}_{nm}.jpg', big, [cv2.IMWRITE_JPEG_QUALITY, 90]); tifffile.imwrite(f'{q}/{out}_{nm}.tif', img); tiles.append(tile(big, nm))
    if nm not in ('studio',):
        lo_ = float(os.environ.get('OV_LO', 0.35)); al = np.clip((img.astype(np.float32) / 255 - lo_) / 0.5, 0, 1)[..., None] * 0.9
        ov = (np.dstack([ctn] * 3) * (1 - al) + np.array([0, 230, 255], np.float32) * al).astype(np.uint8); ov[~cm] = 0
        cv2.imwrite(f'/workspace/views/{out}_{nm}_overlay.jpg', cv2.resize(rot(ov), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
cv2.imwrite(f'/workspace/views/{out}_panel.jpg', grid(tiles, 4), [cv2.IMWRITE_JPEG_QUALITY, 85])
dt = [tile(cv2.resize(rot(render(A)), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), f'studio t{t}') for t, A in sorted(SD.items())]
cv2.imwrite(f'/workspace/views/{out}_studio_depths.jpg', grid(dt, 3), [cv2.IMWRITE_JPEG_QUALITY, 85])
print('VS_DONE', out, 'studio depths', sorted(SD), 'used', T, flush=True)
