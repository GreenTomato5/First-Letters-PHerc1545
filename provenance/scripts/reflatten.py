#!/usr/bin/env python3
"""Re-flatten one tifxyz segment: ARAP from its 3D geometry + straight-fiber constraints, resampled onto a
regular UV grid (same method as flatten_join.py, single piece). Carries _source_id / _grow_evidence along.

  python reflatten.py SEG --name OUT [--fiber-w 2] [--out-scale 0.1] [--pieces runs/fibers.npz]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from flatten_join import Piece, Solver, PATCHES, log  # noqa: E402
from eval_fibers import AFV_DEFAULT, load_fragments, project  # noqa: E402

VERSION = "reflatten 0.1.0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seg")
    ap.add_argument("--name", required=True)
    ap.add_argument("--afv", default=AFV_DEFAULT)
    ap.add_argument("--pieces", default=None, help="fiber_track .npz; use sheet-consistent pieces as fibers")
    ap.add_argument("--fiber-w", type=float, default=2.0)
    ap.add_argument("--on-sheet", type=float, default=5.0)
    ap.add_argument("--min-run", type=float, default=40.0)
    ap.add_argument("--ambig-deg", type=float, default=30.0)
    ap.add_argument("--outer", type=int, default=3)
    ap.add_argument("--arap-iters", type=int, default=15)
    ap.add_argument("--out-scale", type=float, default=0.1)
    a = ap.parse_args()
    t0 = time.time()
    seg = a.seg if os.path.isabs(a.seg) else os.path.join(PATCHES, a.seg)
    out_dir = os.path.join(PATCHES, a.name)
    if os.path.exists(out_dir):
        sys.exit(f"{out_dir} exists")
    A = Piece(seg, 1)
    extra = {}
    for nm in ("_source_id.npy", "_grow_evidence.npy"):
        p = os.path.join(seg, nm)
        if os.path.exists(p):
            extra[nm] = np.load(p)[A.valid_g]
    log(f"{os.path.basename(seg)}: {A.n} verts, {len(A.T)} tris")
    S = Solver([A])
    U = A.rc[:, ::-1] * A.step
    S.factor()
    U = S.solve(U, a.arap_iters)
    s, det = S.distortion(U)
    log(f"ARAP: stretch p5/p95 {np.percentile(s[:,1],5):.3f}/{np.percentile(s[:,0],95):.3f}, flipped {int((det<=0).sum())}")

    # fibers on the surface
    if a.pieces:
        z = np.load(a.pieces)
        k = z["piece"] >= 0
        pts = z["P"][k].astype(np.float64); runid = z["piece"][k]; seq = np.arange(k.sum())
    else:
        try:
            fr = load_fragments(A.xyz_g, A.valid_g, a.afv, 24.0)
            pts = fr["pts"].astype(np.float64)
            o = np.lexsort((fr["seq"], fr["frag"])); pts = pts[o]; runid = fr["frag"][o]; seq = np.arange(len(pts))
        except RuntimeError as e:      # surface entirely outside the AFV z band: plain ARAP
            log(f"no AFV fibers near this surface ({e.__class__.__name__}); flattening without fibers")
            pts = np.zeros((0, 3)); runid = np.zeros(0, int)
    if len(pts):
        rc, ok, depth = project(A.xyz_g, A.valid_g, A.nrm_g, pts, 12.0)
        ok &= (np.abs(depth) <= a.on_sheet) & (pts[:, 2] >= 5062) & (pts[:, 2] <= 7440)
        ids, w, okb = A.bilinear_rows(rc)
        ok &= okb
        sel = np.flatnonzero(ok)
        F = dict(ids=ids[sel], w=w[sel], run=runid[sel])
    else:
        sel = np.zeros(0, int); F = dict(ids=np.zeros((0, 4), int), w=np.zeros((0, 4)), run=np.zeros(0, int))
    log(f"fibers on surface: {len(sel)} points in {len(np.unique(F['run']))} runs")
    if len(sel) == 0:
        a.outer = 0                   # nothing to straighten: keep the ARAP solution

    def fuv(U):
        return (U[F["ids"]] * F["w"][..., None]).sum(1)

    reps = []
    for outer in range(a.outer):
        p = fuv(U)
        _, inv, cnt = np.unique(F["run"], return_inverse=True, return_counts=True)
        nr = inv.max() + 1
        mean = np.zeros((nr, 2)); np.add.at(mean, inv, p); mean /= cnt[:, None]
        d = p - mean[inv]
        cov = np.zeros((nr, 2, 2)); np.add.at(cov, inv, d[:, :, None] * d[:, None, :])
        ev, evec = np.linalg.eigh(cov)
        md = evec[:, :, 1]
        chord = np.sqrt(12 * np.maximum(ev[:, 1] / cnt, 0))
        ang = np.degrees(np.arctan2(md[:, 1], md[:, 0])) % 180
        use = (cnt >= 6) & (chord >= a.min_run)
        is_h = use & (np.minimum(ang, 180 - ang) <= a.ambig_deg)
        is_v = use & (np.abs(ang - 90) <= a.ambig_deg)

        def rows(mask):
            idx = np.flatnonzero(mask[inv])
            if not len(idx):
                return None
            ur, rinv = np.unique(inv[idx], return_inverse=True)
            m = len(idx)
            Pm = sp.csr_matrix((F["w"][idx].ravel(), (np.repeat(np.arange(m), 4), F["ids"][idx].ravel())), shape=(m, S.n))
            Avg = sp.csr_matrix((1.0 / cnt[ur][rinv], (rinv, np.arange(m))), shape=(len(ur), m))
            Ex = sp.csr_matrix((np.ones(m), (np.arange(m), rinv)), shape=(m, len(ur)))
            return (Pm - Ex @ (Avg @ Pm)).tocsr()
        Rh, Rv = rows(is_h), rows(is_v)
        S.rows_u = [(Rv, a.fiber_w)] if Rv is not None else []
        S.rows_v = [(Rh, a.fiber_w)] if Rh is not None else []
        S.factor()
        U = S.solve(U, a.arap_iters)
        s, det = S.distortion(U)
        rep = dict(outer=outer, runs_h=int(is_h.sum()), runs_v=int(is_v.sum()),
                   stretch_p5=float(np.percentile(s[:, 1], 5)), stretch_p95=float(np.percentile(s[:, 0], 95)),
                   flipped=int((det <= 0).sum()))
        reps.append(rep); log("outer", rep)

    # resample
    vpp = 1.0 / a.out_scale
    umin, vmin = U.min(0) - vpp
    Wn, Hn = np.ceil((U.max(0) - U.min(0)) / vpp).astype(int) + 3
    out = np.full((Hn, Wn, 3), np.nan, np.float32)
    xtra = {nm: np.zeros((Hn, Wn), arr.dtype) for nm, arr in extra.items()}
    T = S.T
    uv = (U[T] - [umin, vmin]) / vpp
    x0 = np.floor(uv[..., 0].min(1)).astype(int); y0 = np.floor(uv[..., 1].min(1)).astype(int)
    span = min(int(np.ceil(max((uv[..., 0].max(1) - x0).max(), (uv[..., 1].max(1) - y0).max()))) + 1, 8)
    for dy in range(span):
        for dx in range(span):
            px, py = x0 + dx, y0 + dy
            a_, b_, c_ = uv[:, 0], uv[:, 1], uv[:, 2]
            v0, v1 = b_ - a_, c_ - a_
            v2 = np.stack([px, py], 1) - a_
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / np.where(den == 0, 1, den)
            l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / np.where(den == 0, 1, den)
            l0 = 1 - l1 - l2
            inside = (den > 0) & (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6) & (px >= 0) & (py >= 0) & (px < Wn) & (py < Hn)
            k = np.flatnonzero(inside)
            if not len(k):
                continue
            out[py[k], px[k]] = l0[k, None] * A.X[T[k, 0]] + l1[k, None] * A.X[T[k, 1]] + l2[k, None] * A.X[T[k, 2]]
            lmax = np.argmax(np.stack([l0[k], l1[k], l2[k]], 1), 1)
            vert = T[k, lmax]
            for nm, arr in extra.items():
                xtra[nm][py[k], px[k]] = arr[vert]
    valid = np.isfinite(out).all(-1)
    rows_, cols_ = np.flatnonzero(valid.any(1)), np.flatnonzero(valid.any(0))
    sl = (slice(rows_[0], rows_[-1] + 1), slice(cols_[0], cols_[-1] + 1))
    out, valid = out[sl], valid[sl]
    out[~valid] = -1
    os.makedirs(out_dir)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(os.path.join(out_dir, f"{c}.tif"), np.ascontiguousarray(out[..., i]))
    tifffile.imwrite(os.path.join(out_dir, "mask.tif"), (valid * 255).astype(np.uint8))
    for nm, arr in xtra.items():
        np.save(os.path.join(out_dir, nm), np.where(valid, arr[sl], 0))
    meta = {k: v for k, v in A.meta.items()}
    pv = out[valid]
    meta.update(uuid=a.name, name=a.name, source="reflatten.py", scale=[a.out_scale, a.out_scale],
                bbox=[pv.min(0).tolist(), pv.max(0).tolist()], area_vx2=float(valid.sum() * vpp * vpp),
                area_cm2=float(valid.sum() * vpp * vpp * (9.362e-4) ** 2),
                reflatten=dict(version=VERSION, source_segment=seg, params=vars(a), iterations=reps,
                               runtime_s=round(time.time() - t0, 1)))
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2)
    log(f"wrote {out_dir}: grid {out.shape[:2]}, {meta['area_cm2']:.1f} cm2, {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
