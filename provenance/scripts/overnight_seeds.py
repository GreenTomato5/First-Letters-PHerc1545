# overnight_seeds.py BASE TEX.npy VIEW.jpg OUT.txt OUTVIEW.jpg PREV_SEEDS_GLOB N : seeds for one automatic expansion round.
# Candidates: BASE cells 6-14 cells inside an edge (outer edge or a hole >= 300 cells), papyrus texture >= 0.50, near-vertical sheet
# (|n_z| <= 0.35, normals smoothed 7x7; the grower only follows sheets well from near-vertical seeds), not within 300 vox of any
# earlier seed (all *_in.txt files matching PREV_SEEDS_GLOB) and not within 300 vox of the area the user masked out
# (dme_j2 cells cut in dme_j2_masked). Gaps first: cells next to bays/holes (closing with a 4 mm disk) score +0.3.
# Farthest-point spacing 40 cells (or SPACING), up to N seeds. Optional REGION 'x0,x1,y0,y1' in reading-view fractions, SPACING,
# NZMAX (default 0.35; 1.0 = any sheet orientation, for the patched grower) and EXCL distance (default 300 vox).
import sys, glob, numpy as np, tifffile, cv2
from scipy.ndimage import distance_transform_edt, binary_fill_holes, binary_closing, binary_dilation, uniform_filter, label
from scipy.spatial import cKDTree
base, tf, vj, out, ov, pg, N = sys.argv[1:8]; N = int(N); P = '/workspace/patches'
rd = lambda s: np.stack([tifffile.imread(f'{s}/{c}.tif') for c in 'xyz'], -1).astype(np.float64)
X = rd(base); V = X[..., 0] > 0; H, W = V.shape
inv = ~V; lab, nl = label(inv); sz = np.bincount(lab.ravel()); border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
small = np.isin(lab, [i for i in range(1, nl + 1) if sz[i] < 300 and i not in border])
D = distance_transform_edt(V | small)
n = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)); n = np.stack([uniform_filter(np.where(V, n[..., i], 0), 7) for i in range(3)], -1)
n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
T = np.load(tf); T = np.where(np.isfinite(T), T, 0).astype(np.float32); Tg = cv2.resize(T, (W, H), interpolation=cv2.INTER_NEAREST)
disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81)) > 0
gap = binary_closing(np.pad(V, 45), disk)[45:-45, 45:-45] & ~V; gap |= binary_fill_holes(V) & ~V & ~small
gl, _ = label(gap); gs = np.bincount(gl.ravel()); gs[0] = 0; gap = np.isin(gl, np.flatnonzero(gs >= 1500)); near_gap = binary_dilation(gap, np.ones((25, 25)))
NZ = float(sys.argv[10]) if len(sys.argv) > 10 else 0.35      # max |n_z| (sheet steepness); 1.0 = any orientation (patched grower)
EX = float(sys.argv[11]) if len(sys.argv) > 11 else 300.0     # min distance (vox) from earlier seeds and the masked area
cand = V & (D >= 6) & (D <= 14) & (Tg >= 0.50) & (np.abs(n[..., 2]) <= NZ)
SP = 40
if len(sys.argv) > 8:   # optional region in reading-view fractions "x0,x1,y0,y1" (x = left->right, y = top->bottom) and seed spacing (cells)
    x0, x1, y0, y1 = [float(v) for v in sys.argv[8].split(',')]; yy, xx = np.mgrid[0:H, 0:W]; vx = (H - 1 - yy) / H; vy = xx / W
    cand &= (vx >= x0) & (vx <= x1) & (vy >= y0) & (vy <= y1)
    if len(sys.argv) > 9: SP = int(sys.argv[9])
prev = [np.loadtxt(f, ndmin=2)[:, :3] for f in glob.glob(pg) if open(f).read().strip()]
A = rd(f'{P}/dme_j2'); Am = rd(f'{P}/dme_j2_masked'); cut = A[(A[..., 0] > 0) & (Am[..., 0] <= 0)]
for pts, nm in ((np.concatenate(prev) if prev else np.zeros((0, 3)), 'earlier seeds'), (cut, 'masked area')):
    if len(pts):
        d, _ = cKDTree(pts).query(X[cand], distance_upper_bound=EX); keep = ~np.isfinite(d)
        idx = np.argwhere(cand); cand[tuple(idx[~keep].T)] = False; print('excluded near', nm, int((~keep).sum()))
rc = np.argwhere(cand); print('candidates', len(rc), 'near gaps', int(near_gap[cand].sum()))
sel = []
if len(rc):
    score = Tg[cand] + 0.3 * near_gap[cand]; sel = [int(np.argmax(score))]; dmin = np.hypot(*(rc - rc[sel[0]]).T)
    while len(sel) < N:
        k = int(np.argmax(np.where(dmin >= SP, score, -1)))
        if dmin[k] < SP: break
        sel.append(k); dmin = np.minimum(dmin, np.hypot(*(rc - rc[k]).T))
S = [X[tuple(rc[k])].round().astype(int) for k in sel]
open(out, 'w').write(''.join('%d %d %d\n' % tuple(s) for s in S))
im = cv2.imread(vj)
if im is not None:
    sc = im.shape[1] / (H * 10)
    for i, k in enumerate(sel):
        r, c = rc[k]; p = (int(((H - 1 - r) * 10 + 5) * sc), int((c * 10 + 5) * sc)); col = (255, 0, 255) if near_gap[r, c] else (255, 220, 0)
        cv2.circle(im, p, 22, col, 5); cv2.putText(im, 's%02d' % (i + 1), (p[0] + 26, p[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, 3)
    cv2.imwrite(ov, im, [cv2.IMWRITE_JPEG_QUALITY, 88])
print('seeds', len(S), 'gap seeds', int(sum(near_gap[tuple(rc[k])] for k in sel)))
