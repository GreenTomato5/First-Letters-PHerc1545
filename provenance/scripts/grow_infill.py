#!/usr/bin/env python3
"""grow_infill.py SEG OUT [--close 9] [--max-hole 4000] [--min-hole 4] [--self-test N] [--par 32] : hole / seam-gap infill with the
vc_grow_seg_from_seed tracer (resume mode on m7, same loss model as our grows).

Per hole (enclosed holes + closed notches, <= --max-hole cells): crop SEG around it (+12 cells), downsample x2 to scale 0.05
(20 vox/cell, the step of normal_grids/L0), and resume-grow on /workspace/m7local.zarr with "generations" capped to the hole radius
in tracer steps + 2 (params from /workspace/egrow/params_sec.json). All holes grow in parallel (--par), one thread each.
The grown surface is only used as a target: each hole cell starts at the harmonic guess (our grid, our UV) and moves along its normal
by the median signed distance to the grown points within 12 vox (>= 4 points). Cells the tracer did not reach keep the harmonic guess.
Holes < --min-hole cells are harmonic only. --self-test N: punch N discs (r = 6 cells) into good sheet, report errors vs the truth
(harmonic vs tracer). Writes OUT tifxyz, OUT/infill_map.png (grey sheet, green harmonic, orange tracer), OUT/infill_report.json.
Groundwork for skip detection (not done yet): grow a seam gap from each rim separately; fronts > ~5 vox apart where they meet = skip.
"""
import argparse, json, os, sys, time, shutil, subprocess, glob
import numpy as np, tifffile, cv2
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import binary_fill_holes, binary_dilation, label, distance_transform_edt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser()
ap.add_argument('seg'); ap.add_argument('out'); ap.add_argument('--close', type=int, default=9); ap.add_argument('--max-hole', type=int, default=4000)
ap.add_argument('--min-hole', type=int, default=4); ap.add_argument('--self-test', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--exclude-cut', nargs=2, default=None, metavar=('UNMASKED', 'MASKED'), help='never refill cells the user masked: hole cells within 15 vox (3D) of cells in UNMASKED but not in MASKED stay empty');
ap.add_argument('--par', type=int, default=32); ap.add_argument('--timeout', type=int, default=1200)
a = ap.parse_args(); t0 = time.time()
BIN = '/workspace/vc_seedn/src/build/ci-release-gcc/bin/vc_grow_seg_from_seed'; M7 = '/workspace/m7local.zarr'
X = np.stack([tifffile.imread(f'{a.seg}/{c}.tif') for c in 'xyz'], -1).astype(np.float64); V = X[..., 0] > 0; H, W = V.shape
meta = json.load(open(f'{a.seg}/meta.json')); cell_cm2 = (9.362e-4 / meta['scale'][0]) ** 2
def harmonic(vals, fixed, open_):
    idx = -np.ones(fixed.shape, np.int64); oc = np.argwhere(open_); idx[open_] = np.arange(len(oc))
    A = lil_matrix((len(oc), len(oc))); b = np.zeros((len(oc), vals.shape[-1]))
    for k, (r, c) in enumerate(oc):
        deg = 0
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            r2, c2 = r + dr, c + dc
            if not (0 <= r2 < fixed.shape[0] and 0 <= c2 < fixed.shape[1]): continue
            if fixed[r2, c2]: b[k] += vals[r2, c2]; deg += 1
            elif open_[r2, c2]: A[k, idx[r2, c2]] = -1; deg += 1
        A[k, k] = max(deg, 1)
    A = A.tocsr(); out = vals.copy(); out[open_] = np.stack([spsolve(A, b[:, j]) for j in range(vals.shape[-1])], 1); return out

TRUTH = None
if a.self_test:
    rng = np.random.default_rng(a.seed); D = distance_transform_edt(V); cand = np.argwhere(D >= 14); T = np.zeros_like(V); yy, xx = np.ogrid[:H, :W]
    for r, c in cand[rng.choice(len(cand), a.self_test, replace=False)]: T |= (yy - r) ** 2 + (xx - c) ** 2 <= 36
    TRUTH = X.copy(); V = V & ~T; X[T] = -1
else:
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.close + 1, 2 * a.close + 1)); p = a.close + 2
    C = cv2.morphologyEx(np.pad(V, p).astype(np.uint8), cv2.MORPH_CLOSE, K)[p:-p, p:-p].astype(bool); T = (binary_fill_holes(C) | C) & ~V
if a.exclude_cut:
    U = np.stack([tifffile.imread(f'{a.exclude_cut[0]}/{c}.tif') for c in 'xyz'], -1).astype(np.float64); M = tifffile.imread(f'{a.exclude_cut[1]}/x.tif') > 0
    cutp = U[(U[..., 0] > 0) & ~M]
    if len(cutp):
        _XT = harmonic(X, V, T) if T.any() else X
        d, _ = cKDTree(cutp).query(_XT[T], distance_upper_bound=15); ex = np.zeros_like(T); ex[T] = np.isfinite(d); T &= ~ex
        print(f'excluded {ex.sum()} hole cells near the user-masked area', flush=True)
lab, n = label(T); sz = np.bincount(lab.ravel()); fillids = [i for i in range(1, n + 1) if sz[i] <= a.max_hole]; fill = np.isin(lab, fillids)
print(f'{n} holes, fillable {fill.sum() * cell_cm2:.2f} cm2 in {len(fillids)} holes', flush=True)

XH = harmonic(X, V, fill)
bad = fill & ~np.isfinite(XH).all(-1)          # cells not connected to any sheet cell: singular rows -> NaN; leave them empty
if bad.any(): print(f'dropping {bad.sum()} unconnected hole cells', flush=True); fill &= ~bad; lab[bad] = 0; XH[bad] = -1
_, (ir, ic) = distance_transform_edt(~(V | fill), return_indices=True); Xf = XH[ir, ic]
N = np.cross(np.gradient(Xf, axis=1), np.gradient(Xf, axis=0)); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9
print(f'harmonic guess {time.time() - t0:.0f} s', flush=True)
TMP = os.path.join(a.out, '_grow'); shutil.rmtree(TMP, ignore_errors=True); os.makedirs(TMP)
base_params = json.load(open('/workspace/egrow/params_sec.json'))
jobs = []
for i in fillids:
    if sz[i] < a.min_hole: continue
    hm = lab == i
    if not hm.any(): continue                      # all its cells were dropped as unconnected
    rr, cc = np.nonzero(binary_dilation(hm, np.ones((25, 25)))); r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    r0 -= r0 % 2; c0 -= c0 % 2
    crop = X[r0:r1, c0:c1].copy(); crop[~V[r0:r1, c0:c1]] = -1; crop = crop[::2, ::2]
    if (crop[..., 0] > 0).sum() < 20: continue
    d = os.path.join(TMP, f'h{i}'); os.makedirs(f'{d}/in'); os.makedirs(f'{d}/out')
    for k, c in enumerate('xyz'): tifffile.imwrite(f'{d}/in/{c}.tif', crop[..., k].astype(np.float32))
    m = dict(meta); m.update(scale=[meta['scale'][0] / 2, meta['scale'][1] / 2], uuid=f'h{i}', name=f'h{i}'); json.dump(m, open(f'{d}/in/meta.json', 'w'))
    gen = int(np.ceil(distance_transform_edt(hm[r0:r1, c0:c1]).max() * 10 / 20)) + 2
    pp = dict(base_params); pp.update(generations=gen, thread_limit=1, step_size=20.0, normal_grid_path='/workspace/normal_grids/L0', cache_root='/workspace/vc_cache_m7')
    pp.pop('seed_normal', None); json.dump(pp, open(f'{d}/params.json', 'w')); jobs.append((i, d, gen))
print(f'{len(jobs)} tracer jobs', flush=True)
env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
def run(job):
    i, d, gen = job
    with open(f'{d}/grow.log', 'w') as lf:
        try: rc = subprocess.run([BIN, '-v', M7, '-t', f'{d}/out', '-p', f'{d}/params.json', '--resume', f'{d}/in', '--resume-opt', 'skip',
                                  '--resume-generations', str(gen)], stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=a.timeout).returncode
        except subprocess.TimeoutExpired: rc = 'timeout'
    return i, rc
with ThreadPoolExecutor(a.par) as ex: res = list(ex.map(run, jobs))
print(f'tracer done {time.time() - t0:.0f} s; exit codes {sorted(set(str(r) for _, r in res))}', flush=True)
XO = XH.copy(); TR = np.zeros((H, W), bool); per = []
for i, d, gen in jobs:
    outs = [o for o in glob.glob(f'{d}/out/*/x.tif')]
    if not outs: per.append(dict(hole=i, grown=False)); continue
    od = os.path.dirname(sorted(outs, key=os.path.getmtime)[-1]); G = np.stack([tifffile.imread(f'{od}/{c}.tif') for c in 'xyz'], -1).astype(np.float64)
    gv = G[..., 0] > 0; G[~gv] = np.nan                        # tracer grid is 20 vox: upsample x4 (5 vox) inside valid quads
    up = np.stack([cv2.resize(np.nan_to_num(G[..., k]), (G.shape[1] * 4, G.shape[0] * 4), interpolation=cv2.INTER_LINEAR) for k in range(3)], -1)
    uv = cv2.resize(gv.astype(np.float32), (G.shape[1] * 4, G.shape[0] * 4), interpolation=cv2.INTER_LINEAR) > 0.999
    gp = up[uv]
    if len(gp) < 10: per.append(dict(hole=i, grown=False)); continue
    t = cKDTree(gp); hc = np.argwhere(lab == i); P = XH[lab == i]; Nn = N[lab == i]; moved = 0
    # our surface and m7 (what the tracer follows) can sit a few vox apart: measure the tracer's offset on the rim (sheet cells
    # within 3 cells of the hole) and remove it, so the tracer gives the SHAPE inside the hole, anchored to our sheet
    rim = binary_dilation(lab == i, np.ones((7, 7))) & V; ro = []
    for pr, nr, js in zip(X[rim], N[rim], t.query_ball_point(X[rim], 12.0)):
        if len(js) >= 4: ro.append(np.median((gp[js] - pr) @ nr))
    bias = float(np.median(ro)) if len(ro) >= 5 else None
    if bias is None: per.append(dict(hole=i, grown=True, rim_samples=len(ro))); continue
    for k, js in enumerate(t.query_ball_point(P, 12.0)):
        if len(js) < 4: continue
        o = (gp[js] - P[k]) @ Nn[k]; XO[hc[k][0], hc[k][1]] = P[k] + (np.median(o) - bias) * Nn[k]; TR[hc[k][0], hc[k][1]] = True; moved += 1
    per.append(dict(hole=i, grown=True, cells=int(len(hc)), tracer_cells=moved, rim_bias=round(bias, 2)))
OUT = np.where((V | fill)[..., None], XO, -1.0); OUT[V] = X[V]
rep = dict(params=vars(a), holes=int(n), filled_cm2=round(float(fill.sum() * cell_cm2), 3), tracer_cells=int(TR.sum()), per_hole=per, runtime_s=round(time.time() - t0))
if TRUTH is not None:
    eh = np.linalg.norm(XH[T] - TRUTH[T], axis=1); eo = np.linalg.norm(XO[T] - TRUTH[T], axis=1); tr = TR[T]
    rep['self_test'] = dict(harmonic_med=round(float(np.median(eh)), 2), harmonic_p90=round(float(np.percentile(eh, 90)), 2),
                            tracer_med=round(float(np.median(eo)), 2), tracer_p90=round(float(np.percentile(eo, 90)), 2), frac_tracer=round(float(tr.mean()), 2),
                            on_tracer_cells_harm_med=round(float(np.median(eh[tr])), 2) if tr.any() else None,
                            on_tracer_cells_tracer_med=round(float(np.median(eo[tr])), 2) if tr.any() else None)
    print('SELF_TEST', json.dumps(rep['self_test']), flush=True)
for k, c in enumerate('xyz'): tifffile.imwrite(f'{a.out}/{c}.tif', OUT[..., k].astype(np.float32))
meta.update(uuid=os.path.basename(a.out), name=os.path.basename(a.out), source='grow_infill.py', grow_infill=vars(a)); json.dump(meta, open(f'{a.out}/meta.json', 'w'), indent=1)
img = np.full((H, W, 3), 255, np.uint8); img[V] = (150, 150, 150); img[fill] = (60, 200, 60); img[TR] = (40, 160, 255)
cv2.imwrite(f'{a.out}/infill_map.png', np.ascontiguousarray(np.rot90(img, -1))); json.dump(rep, open(f'{a.out}/infill_report.json', 'w'), indent=1)
print('INFILL_DONE', json.dumps({k: v for k, v in rep.items() if k not in ('params', 'per_hole')}), flush=True)
