# v2_recto.py PROB.zarr SLAB.zarr ANNOT.json OUT_PREFIX [WIN=16] [SIG=6]
# Recto depth from Qual's v2 output: per pixel, horizontal-fibre probability (layers blurred in-plane by SIG px) -> depth of its peak
# within +-WIN of the surface (sub-voxel). Vertical-fibre peak likewise. Checked against the user's traced fibres (annotator JSON).
# Writes: _depth.npy (rows x cols, float16, NaN = no clear peak), _recto_view.jpg (CT on the recto layer), _depth.png, _check.json
import sys, json, numpy as np, zarr, cv2
pf, sf, af, op = sys.argv[1:5]; WIN = int(sys.argv[5]) if len(sys.argv) > 5 else 16; SIG = float(sys.argv[6]) if len(sys.argv) > 6 else 6
P = zarr.open(pf, mode='r'); S = zarr.open(sf, mode='r')['0']; _, L, R, C = P.shape; c0 = L // 2
D = np.full((R, C), np.nan, np.float32); DV = np.full((R, C), np.nan, np.float32); PK = np.zeros((R, C), np.float32)
VIEW = np.zeros((R, C), np.float32); SURF = np.zeros((R, C), np.float32)
BS = 256
for r in range(0, R, BS):
    r1 = min(R, r + BS); ra, rb = max(0, r - 24), min(R, r1 + 24)
    def prof(ch):
        a = np.asarray(P[ch, c0 - WIN - 1:c0 + WIN + 2, ra:rb, :]).astype(np.float32) / 255
        return np.stack([cv2.GaussianBlur(l, (0, 0), SIG) for l in a])[:, r - ra:r1 - ra]
    for ch, out in ((1, D), (0, DV)):
        s = prof(ch); j = np.clip(np.argmax(s, 0), 1, s.shape[0] - 2)
        a_, b_, c_ = [np.take_along_axis(s, (j + d)[None], 0)[0] for d in (-1, 0, 1)]; den = a_ - 2 * b_ + c_
        off = np.where(np.abs(den) > 1e-6, 0.5 * (a_ - c_) / np.where(np.abs(den) > 1e-6, den, 1), 0)
        dep = (j - WIN - 1 + np.clip(off, -1, 1)).astype(np.float32); ok = b_ > 0.08
        out[r:r1] = np.where(ok, dep, np.nan)
        if ch == 1: PK[r:r1] = b_
    ct = np.asarray(S[:, r:r1, :]).astype(np.float32); valid = ct[c0] > 0
    dd = np.nan_to_num(D[r:r1], nan=0.0); Lf = np.clip(c0 + dd, 0, L - 2); l0 = np.floor(Lf).astype(int); fr = Lf - l0
    VIEW[r:r1] = np.take_along_axis(ct, l0[None], 0)[0] * (1 - fr) + np.take_along_axis(ct, (l0 + 1)[None], 0)[0] * fr
    SURF[r:r1] = ct[c0]; D[r:r1][~valid] = np.nan; DV[r:r1][~valid] = np.nan
    print('rows', r, flush=True)
np.save(op + '_depth.npy', D.astype(np.float16)); np.save(op + '_vdepth.npy', DV.astype(np.float16))
v = SURF > 0
def tojpg(a, f):
    lo, hi = np.percentile(a[v], [1, 99.7]); g = (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8); g = cv2.createCLAHE(2.0, (16, 16)).apply(g); g[~v] = 0
    cv2.imwrite(f, np.rot90(g, -1), [cv2.IMWRITE_JPEG_QUALITY, 90])
tojpg(VIEW, op + '_recto_view.jpg'); tojpg(SURF, op + '_surface_view.jpg')
im = cv2.applyColorMap((np.clip((np.nan_to_num(D) + 12) / 24, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET); im[np.isnan(D)] = 60; im[~v] = 0
cv2.imwrite(op + '_depth.png', cv2.resize(np.rot90(im, -1), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
# check against traced fibres
A = json.load(open(af)) if af != '-' else None; chk = {}
if A:
    M = A['meta']; Hr = M['render_shape'][1]
    for fam, F in (('H', D), ('V', DV)):
        diffs = []
        for f in A['fibers']:
            if f['family'] != fam: continue
            Rg = M['regions'][f['region']]
            for x, y, l in f['points']:
                rr, cc = int(round(Hr - 1 - (Rg['x0'] + x))), int(round(Rg['y0'] + y))
                if 0 <= rr < R and 0 <= cc < C and np.isfinite(F[rr, cc]): diffs.append(F[rr, cc] - l)
        d = np.array(diffs); chk[fam] = dict(points=len(d), median_abs=round(float(np.median(np.abs(d))), 2) if len(d) else None,
                                            within2=round(float((np.abs(d) <= 2).mean()), 2) if len(d) else None, within4=round(float((np.abs(d) <= 4).mean()), 2) if len(d) else None,
                                            bias=round(float(np.median(d)), 2) if len(d) else None)
rep = dict(recto_depth_p5_50_95=np.round(np.nanpercentile(D[v], [5, 50, 95]), 2).tolist(), recto_found_frac=round(float(np.isfinite(D[v]).mean()), 3),
           verso_depth_p5_50_95=np.round(np.nanpercentile(DV[v], [5, 50, 95]), 2).tolist(), check_vs_traces=chk)
print(json.dumps(rep)); json.dump(rep, open(op + '_check.json', 'w'), indent=1)
