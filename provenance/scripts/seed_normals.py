# seed_normals.py BASE IN.txt OUT.txt : append the BASE sheet normal (n = cross(d/dcol, d/drow), smoothed 7x7 cells, unit) at the
# nearest valid BASE cell to every seed "x y z" -> "x y z nx ny nz". Using BASE's normal gives grows BASE's handedness (no mirroring).
import sys, numpy as np, tifffile
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
base, fi, fo = sys.argv[1:4]
X = np.stack([tifffile.imread(f'{base}/{c}.tif') for c in 'xyz'], -1).astype(np.float64); V = X[..., 0] > 0
n = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)); n = np.stack([uniform_filter(np.where(V, n[..., i], 0), 7) for i in range(3)], -1)
n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
T = cKDTree(X[V]); N = n[V]; out = []
for l in open(fi):
    p = l.split()
    if len(p) < 3: continue
    q = np.array([float(v) for v in p[:3]]); d, k = T.query(q)
    out.append('%s %s %s %.4f %.4f %.4f\n' % (p[0], p[1], p[2], *N[k])); print(p[:3], 'dist to base', round(d, 1), 'normal', np.round(N[k], 3))
open(fo, 'w').write(''.join(out))
