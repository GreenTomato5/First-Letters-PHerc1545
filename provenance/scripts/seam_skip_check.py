# seam_skip_check.py POSTDIR BASE FINAL : is any joined piece a sheet skip (one wrap off) that the join's depth match hid?
# For every accepted join in POSTDIR/log (MERGE CUR + PIECE -> OUT):
#  (a) pre-join geometry: cells of the cleaned PIECE within 40 vox laterally of BASE, signed normal offset to BASE (BASE normals, 7x7
#      smoothed): fraction |off|<3 (same sheet), 3-12 (ambiguous / neighbouring wrap in compressed areas), >=12 (other wrap);
#  (b) the join log's seam numbers: B verts glued on A's sheet vs near-but-off-sheet, seam offset p10/p90;
#  (c) holes in FINAL (enclosed + closed notches) that touch both this piece's cells and older cells = gap left along the seam.
# Verdict SKIP? when the near cells are mostly off-sheet (median |off| >= 4) or (b) shows more off-sheet than glued verts.
import sys, re, glob, json, numpy as np, tifffile, cv2
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter, binary_fill_holes, binary_dilation, label, distance_transform_edt
post, base, final = sys.argv[1:4]; P = '/workspace/patches'
rd = lambda s: np.stack([tifffile.imread(f'{P}/{s}/{c}.tif') for c in 'xyz'], -1).astype(np.float64)
def nrm(X, V):
    _, (ir, ic) = distance_transform_edt(~V, return_indices=True); Xf = X[ir, ic]
    n = np.cross(np.gradient(Xf, axis=1), np.gradient(Xf, axis=0)); n = np.stack([uniform_filter(n[..., i], 7) for i in range(3)], -1)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
B = rd(base); BV = B[..., 0] > 0; BN = nrm(B, BV); BP = B[BV]; BNP = BN[BV]; tree = cKDTree(BP)
F = rd(final); FV = F[..., 0] > 0
K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)); C = cv2.morphologyEx(np.pad(FV, 11).astype(np.uint8), cv2.MORPH_CLOSE, K)[11:-11, 11:-11].astype(bool)
HOLE = (binary_fill_holes(C) | C) & ~FV; HL, _ = label(HOLE)
joins = re.findall(r'MERGE (\S+) \+ (\S+) -> ([^:\s]+)', open(f'{post}/log').read())
# ownership of FINAL cells: first chain step within 15 vox
fp = F[FV]; own = np.full(len(fp), -1)
for k, s in enumerate([base] + [j[2] for j in joins]):
    todo = np.flatnonzero(own < 0)
    if not len(todo): break
    X = rd(s); d, _ = cKDTree(X[X[..., 0] > 0]).query(fp[todo], distance_upper_bound=15); own[todo[np.isfinite(d)]] = k
O = np.full(FV.shape, -1); O[FV] = own
rows = []
for k, (cur, pc, out) in enumerate(joins, 1):
    X = rd(pc); V = X[..., 0] > 0; Q = X[V]
    d, j = tree.query(Q, distance_upper_bound=60); ok = np.isfinite(d); j = np.minimum(j, len(BP) - 1)
    off = np.einsum('ij,ij->i', Q - BP[j], BNP[j]); lat = np.sqrt(np.maximum(d ** 2 - off ** 2, 0)); near = ok & (lat <= 40)
    ao = np.abs(off[near]); r = dict(join=out, piece=pc, near_cells=int(near.sum()))
    if near.sum():
        r.update(med_abs_off=round(float(np.median(ao)), 1), same=round(float((ao < 3).mean()), 2), ambig=round(float(((ao >= 3) & (ao < 12)).mean()), 2), other=round(float((ao >= 12).mean()), 2))
    lg = open(f'{post}/logs/join_{out}.log').read()
    m = re.search(r'glue: (\d+) B verts on A.s sheet; (\d+) B verts near A but off-sheet \(normal offset median ([-\d.]+)', lg)
    if m: r.update(glued=int(m.group(1)), off_sheet=int(m.group(2)), off_sheet_med=float(m.group(3)))
    m = re.search(r'seam offset median ([-+\d.]+) \(p10 ([-+\d.]+), p90 ([-+\d.]+)\)', lg)
    if m: r.update(seam_p10=float(m.group(2)), seam_p90=float(m.group(3)))
    mine = O == k; older = (O >= 0) & (O < k)
    hs = set(np.unique(HL[binary_dilation(mine, np.ones((3, 3))) & HOLE])) & set(np.unique(HL[binary_dilation(older, np.ones((3, 3))) & HOLE])) - {0}
    r['seam_hole_cells'] = int(np.isin(HL, list(hs)).sum()) if hs else 0
    sk = (r.get('med_abs_off', 0) >= 4) or (r.get('off_sheet', 0) > r.get('glued', 1))
    r['verdict'] = 'SKIP?' if sk else ('check' if r.get('ambig', 0) >= 0.4 or r['seam_hole_cells'] > 50 else 'ok')
    rows.append(r); print(json.dumps(r), flush=True)
json.dump(rows, open(f'{post}/skip_check.json', 'w'), indent=1); print('SKIP_CHECK_DONE')
