#!/usr/bin/env python3
"""Join two tifxyz pieces and flatten them together so AFV fibers become straight lines.

Instead of fitting B's 2D grid onto A's (join_tifxyz.py), both pieces are re-flattened from their 3D geometry
in one solve:
  * ARAP (as-rigid-as-possible) energy on each piece's triangle mesh -> UV close to isometric, no folds
  * glue: B points that lie on A's surface (lateral + normal distance small) get the same UV as that spot of A;
    overlap that is on a *different* sheet is never glued and is dropped from B in the output
  * fibers: AFV traces lying on the sheet (|normal depth| <= on_sheet) are split into runs; each run is
    classed as row-like or column-like from its current UV direction (no family labels) and softly
    constrained to a constant v (rows) or constant u (columns)
Then xyz is resampled onto a regular UV grid at --out-scale and written as a new tifxyz with _source_id.npy.

  python flatten_join.py A_DIR B_DIR --name OUT [--fiber-w 2] [--out-scale 0.1]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import tifffile
from scipy.spatial import cKDTree
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser("<WORKDIR>/refinement/v61/afv_refine_v0_6_1/afv_refine_project"))
from afv_refine.geometry import compute_normals, densify  # noqa: E402
from afv_refine.tifxyz import load_tifxyz  # noqa: E402
from eval_fibers import AFV_DEFAULT, load_fragments, project  # noqa: E402

VERSION = "flatten_join 0.1.0"
PATCHES = os.path.expanduser("<VC3D_CACHE>/open_data/segments/PHerc1545/patches")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ----------------------------------------------------------------------------------------------- mesh
class Piece:
    def __init__(self, path, dens, trim=0):
        self.path = path
        S = load_tifxyz(path)
        self.meta = S.meta
        self.scale0 = float(S.meta.get("scale", [0.05])[0])
        valid = S.in_mask
        if trim:
            from scipy.ndimage import binary_erosion
            valid = binary_erosion(valid, iterations=trim)
        xyz, v, _ = densify(S.xyz, S.valid & valid, valid, dens)
        v &= np.isfinite(xyz).all(-1)
        self.xyz_g, self.valid_g = xyz, v
        self.nrm_g, _ = compute_normals(xyz, v, 2.0)
        self.step = 1.0 / (self.scale0 * dens)          # nominal voxels per grid step
        H, W = v.shape
        self.vid = -np.ones((H, W), np.int64)
        self.vid[v] = np.arange(v.sum())
        self.X = xyz[v].astype(np.float64)
        self.N = self.nrm_g[v].astype(np.float64)
        rr, cc = np.nonzero(v)
        self.rc = np.stack([rr, cc], 1).astype(np.float64)
        q = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
        i, j = np.nonzero(q)
        a, b, c, d = self.vid[i, j], self.vid[i, j + 1], self.vid[i + 1, j], self.vid[i + 1, j + 1]
        T = [np.stack([a, b, d], 1), np.stack([a, d, c], 1)]
        # quads with exactly 3 valid corners contribute their one triangle (keeps ragged edges / thin necks)
        V = v
        q3 = (V[:-1, :-1].astype(int) + V[1:, :-1] + V[:-1, 1:] + V[1:, 1:]) == 3
        i3, j3 = np.nonzero(q3)
        A_, B_, C_, D_ = self.vid[i3, j3], self.vid[i3, j3 + 1], self.vid[i3 + 1, j3], self.vid[i3 + 1, j3 + 1]
        for miss, tri in ((A_ < 0, (B_, D_, C_)), (B_ < 0, (A_, D_, C_)), (C_ < 0, (A_, B_, D_)), (D_ < 0, (A_, B_, C_))):
            if miss.any():
                T.append(np.stack([t[miss] for t in tri], 1))
        self.T = np.concatenate(T)
        self.n = len(self.X)

    def bilinear_rows(self, rc):
        """Sparse rows (len(rc) x n) interpolating vertex values at sub-pixel grid positions; ok mask."""
        H, W = self.valid_g.shape
        r0 = np.floor(rc[:, 0]).astype(int)
        c0 = np.floor(rc[:, 1]).astype(int)
        ok = (r0 >= 0) & (c0 >= 0) & (r0 < H - 1) & (c0 < W - 1)
        r0, c0 = np.clip(r0, 0, H - 2), np.clip(c0, 0, W - 2)
        fr, fc = rc[:, 0] - r0, rc[:, 1] - c0
        ids = np.stack([self.vid[r0, c0], self.vid[r0, c0 + 1], self.vid[r0 + 1, c0], self.vid[r0 + 1, c0 + 1]], 1)
        w = np.stack([(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc], 1)
        ok &= (ids >= 0).all(1)
        return ids, w, ok


def local_frames(X, T):
    """Isometric 2D coordinates of each 3D triangle: (nt,3,2), and cotan weights per edge (nt,3)."""
    p0, p1, p2 = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
    e1 = p1 - p0
    l1 = np.linalg.norm(e1, axis=1)
    ex = e1 / l1[:, None]
    nrm = np.cross(e1, p2 - p0)
    ey = np.cross(nrm / np.linalg.norm(nrm, axis=1)[:, None], ex)
    loc = np.zeros((len(T), 3, 2))
    loc[:, 1, 0] = l1
    loc[:, 2, 0] = ((p2 - p0) * ex).sum(1)
    loc[:, 2, 1] = ((p2 - p0) * ey).sum(1)
    cot = np.zeros((len(T), 3))          # weight for edge opposite vertex k: edge (k+1,k+2)
    for k in range(3):
        a = loc[:, (k + 1) % 3] - loc[:, k]
        b = loc[:, (k + 2) % 3] - loc[:, k]
        cr = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        cot[:, k] = (a * b).sum(1) / np.maximum(np.abs(cr), 1e-9)
    return loc, np.clip(cot, 1e-3, 10) * 0.5


# ----------------------------------------------------------------------------------------------- solver
class Solver:
    def __init__(self, pieces):
        self.pieces = pieces
        self.off = np.cumsum([0] + [p.n for p in pieces])
        self.n = int(self.off[-1])
        T, loc, w = [], [], []
        for p, o in zip(pieces, self.off):
            lo, ww = local_frames(p.X, p.T)
            ok = np.isfinite(lo).all((1, 2)) & np.isfinite(ww).all(1)
            T.append(p.T[ok] + o); loc.append(lo[ok]); w.append(ww[ok])
        self.T, self.loc, self.w = np.concatenate(T), np.concatenate(loc), np.concatenate(w)
        # Laplacian
        I, J, V = [], [], []
        for k in range(3):
            i, j = self.T[:, (k + 1) % 3], self.T[:, (k + 2) % 3]
            ww = self.w[:, k]
            I += [i, j, i, j]; J += [i, j, j, i]; V += [ww, ww, -ww, -ww]
        self.L = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(self.n, self.n))
        self.rows_u, self.rows_v, self.rows_both = [], [], []   # (sparse matrix, weight)
        self.pin = None   # (vertex idx, target uv (k,2), weight): hard-ish positional pins

    def rhs(self, U):
        """ARAP local step + right-hand side."""
        T, loc, w = self.T, self.loc, self.w
        S = np.zeros((len(T), 2, 2))
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            du = U[T[:, i]] - U[T[:, j]]
            dx = loc[:, i] - loc[:, j]
            S += w[:, k, None, None] * du[:, :, None] * dx[:, None, :]
        Uu, _, Vt = np.linalg.svd(S)
        R = Uu @ Vt
        bad = np.linalg.det(R) < 0
        Uu[bad, :, 1] *= -1
        R = Uu @ Vt
        b = np.zeros((self.n, 2))
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            dx = loc[:, i] - loc[:, j]
            r = w[:, k, None] * np.einsum("tab,tb->ta", R, dx)
            np.add.at(b, T[:, i], r)
            np.add.at(b, T[:, j], -r)
        return b

    def factor(self, eps=1e-6):
        Mu = self.L.copy().tolil().tocsr()
        Mv = self.L.copy()
        for A, wt in self.rows_both:
            Mu = Mu + wt * (A.T @ A); Mv = Mv + wt * (A.T @ A)
        for A, wt in self.rows_u:
            Mu = Mu + wt * (A.T @ A)
        for A, wt in self.rows_v:
            Mv = Mv + wt * (A.T @ A)
        if self.pin is not None:
            pi_, _, pw = self.pin; Pd = sp.csr_matrix((np.full(len(pi_), pw), (pi_, pi_)), shape=(self.n, self.n)); Mu = Mu + Pd; Mv = Mv + Pd
        I = sp.identity(self.n) * eps
        self.fu = spla.factorized((Mu + I).tocsc())
        self.fv = spla.factorized((Mv + I).tocsc())

    def solve(self, U0, iters, eps=1e-6):
        U = U0.copy()
        for it in range(iters):
            b = self.rhs(U) + eps * U          # eps*U keeps gauge (tiny pull to previous solution)
            if self.pin is not None:
                b[self.pin[0]] += self.pin[2] * self.pin[1]
            U = np.stack([self.fu(b[:, 0]), self.fv(b[:, 1])], 1)
        return U

    def distortion(self, U):
        """Per-triangle singular values of the UV/3D map, and flipped triangle count."""
        T, loc = self.T, self.loc
        e1x, e2x = loc[:, 1] - loc[:, 0], loc[:, 2] - loc[:, 0]
        e1u, e2u = U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]]
        Xm = np.stack([e1x, e2x], 2)
        Um = np.stack([e1u, e2u], 2)
        Jm = Um @ np.linalg.inv(Xm)
        s = np.linalg.svd(Jm, compute_uv=False)
        det = np.linalg.det(Jm)
        return s, det


def sparse_rows(ids, w, n, off):
    m = len(ids)
    r = np.repeat(np.arange(m), ids.shape[1])
    return sp.csr_matrix((w.ravel(), (r, ids.ravel() + off)), shape=(m, n))


# ----------------------------------------------------------------------------------------------- pipeline
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--name", required=True)
    ap.add_argument("--afv", default=AFV_DEFAULT)
    ap.add_argument("--dens", type=int, default=2, help="mesh densify factor over the input grid")
    ap.add_argument("--glue-normal", type=float, default=4.0, help="max |normal offset| (vox) to glue B onto A")
    ap.add_argument("--glue-lateral", type=float, default=6.0)
    ap.add_argument("--overlap-drop", type=float, default=30.0,
                    help="B output pixels within this 3D distance of A are dropped (A wins)")
    ap.add_argument("--glue-w", type=float, default=50.0)
    ap.add_argument("--fiber-w", type=float, default=2.0)
    ap.add_argument("--on-sheet", type=float, default=5.0)
    ap.add_argument("--min-run", type=float, default=40.0, help="min run chord (vox) to constrain")
    ap.add_argument("--ambig-deg", type=float, default=30.0, help="runs this far from both axes are ignored")
    ap.add_argument("--outer", type=int, default=3)
    ap.add_argument("--arap-iters", type=int, default=15)
    ap.add_argument("--out-scale", type=float, default=0.1)
    ap.add_argument("--depth-match", type=int, default=1, help="shift B along its normal to meet A's depth at the seam")
    ap.add_argument("--depth-match-max", type=float, default=12.0, help="ignore seam offsets beyond this (other sheet)")
    ap.add_argument("--depth-match-fade", type=float, default=200.0, help="e-folding distance (vox) of the shift into B")
    ap.add_argument("--rot90", type=int, default=0, help="rotate output grid by k*90 deg (display orientation)")
    ap.add_argument("--trim-b", type=int, default=1, help="erode B's mask by this many input px (ragged edges)")
    ap.add_argument("--freeze-a", type=float, default=0.0, help="seam-only: keep A flat except a band of this many vox (A UV) around the glue")
    a = ap.parse_args()
    t0 = time.time()
    pa = a.a if os.path.isabs(a.a) else os.path.join(PATCHES, a.a)
    pb = a.b if os.path.isabs(a.b) else os.path.join(PATCHES, a.b)
    out_dir = os.path.join(PATCHES, a.name)
    if os.path.exists(out_dir):
        sys.exit(f"{out_dir} exists; pick another --name")

    A, B = Piece(pa, a.dens), Piece(pb, a.dens, trim=a.trim_b)
    log(f"A {os.path.basename(pa)}: {A.n} verts, {len(A.T)} tris; B {os.path.basename(pb)}: {B.n} verts, {len(B.T)} tris")

    # ---- glue: B vertices that lie on A's sheet
    rcB_on_A, okg, dep = project(A.xyz_g, A.valid_g, A.nrm_g, B.X, a.glue_lateral + a.glue_normal)
    # lateral distance = distance between B point and its projection onto A's tangent plane
    ids, w, okb = A.bilinear_rows(rcB_on_A)
    pA = (A.X[np.where(ids >= 0, ids, 0)] * w[..., None]).sum(1)
    lat = np.linalg.norm((B.X - pA) - dep[:, None] * A.N[np.where(ids[:, 0] >= 0, ids[:, 0], 0)], axis=1)
    glue = okg & okb & (np.abs(dep) <= a.glue_normal) & (lat <= a.glue_lateral)
    near = okg & okb & (np.abs(dep) <= a.overlap_drop)
    log(f"glue: {int(glue.sum())} B verts on A's sheet; {int((near & ~glue).sum())} B verts near A but off-sheet "
        f"(normal offset median {np.median(dep[near & ~glue]) if (near & ~glue).any() else 0:.1f} vox)")
    # ---- depth match: move B along the normal so it meets A at the same depth, fading away from the seam
    seam_rep = None
    if a.depth_match:
        samp = okg & okb & (np.abs(dep) <= a.depth_match_max) & (lat <= 3 * a.glue_lateral)
        if samp.sum() >= 20:
            from scipy.ndimage import distance_transform_edt, gaussian_filter
            Hb, Wb = B.valid_g.shape
            m = np.zeros((Hb, Wb)); d0 = np.zeros((Hb, Wb))
            rb, cb = B.rc[samp, 0].astype(int), B.rc[samp, 1].astype(int)
            m[rb, cb] = 1; d0[rb, cb] = dep[samp]
            sig = 3.0
            num, den = gaussian_filter(d0, sig), gaussian_filter(m, sig)
            dist, ind = distance_transform_edt(den < 1e-3, return_indices=True)
            fill = np.where(den >= 1e-3, num / np.maximum(den, 1e-9), 0)
            fill = fill[ind[0], ind[1]]
            fade = np.exp(-dist * B.step / a.depth_match_fade)
            field = (fill * fade)[B.valid_g]
            # direction: A's normal near the seam, B's own normal elsewhere, sign-aligned
            nA = A.N[np.where(ids[:, 0] >= 0, ids[:, 0], 0)]
            sgn = np.sign(np.nanmean((nA[samp] * B.N[samp]).sum(1)))
            field = np.nan_to_num(field); sgn = 1.0 if not np.isfinite(sgn) else sgn
            B.X = B.X - field[:, None] * sgn * np.nan_to_num(B.N)
            B.xyz_g[B.valid_g] = B.X.astype(np.float32)
            B.nrm_g, _ = compute_normals(B.xyz_g, B.valid_g, 2.0)
            B.N = B.nrm_g[B.valid_g].astype(np.float64); bad = ~np.isfinite(B.N).all(1); B.N[bad] = np.nan_to_num(B.N[bad])
            seam_rep = dict(samples=int(samp.sum()), offset_median=float(np.median(dep[samp])),
                            offset_p10=float(np.percentile(dep[samp], 10)), offset_p90=float(np.percentile(dep[samp], 90)),
                            max_shift=float(np.abs(field).max()))
            log(f"depth match: B shifted along normal, seam offset median {seam_rep['offset_median']:+.1f} "
                f"(p10 {seam_rep['offset_p10']:+.1f}, p90 {seam_rep['offset_p90']:+.1f}), fade {a.depth_match_fade} vox")
            rcB_on_A, okg, dep = project(A.xyz_g, A.valid_g, A.nrm_g, B.X, a.glue_lateral + a.glue_normal)
            ids, w, okb = A.bilinear_rows(rcB_on_A)
            pA = (A.X[np.where(ids >= 0, ids, 0)] * w[..., None]).sum(1)
            lat = np.linalg.norm((B.X - pA) - dep[:, None] * A.N[np.where(ids[:, 0] >= 0, ids[:, 0], 0)], axis=1)
            glue = okg & okb & (np.abs(dep) <= a.glue_normal) & (lat <= a.glue_lateral)
            near = okg & okb & (np.abs(dep) <= a.overlap_drop)
            log(f"after depth match: glue {int(glue.sum())}, |offset| median on glue {np.median(np.abs(dep[glue])):.2f} vox")
    if glue.sum() < 50:
        sys.exit("too few glue points: pieces do not share a sheet")
    gi = np.flatnonzero(glue)

    A_full, ids_full = A, ids
    UA_full = A.rc[:, ::-1] * A.step
    if a.freeze_a > 0:
        tg = (UA_full[np.where(ids[gi] >= 0, ids[gi], 0)] * w[gi][..., None]).sum(1)
        dA, _ = cKDTree(tg).query(UA_full)
        band = dA <= a.freeze_a
        ring = band & (dA > a.freeze_a - 2.5 * A.step)
        bandgrid = np.zeros_like(A.valid_g); _r, _c = A.rc[band].astype(int).T; bandgrid[_r, _c] = True   # fibre query only here
        remap = np.full(A.n, -1); remap[band] = np.arange(band.sum())
        class _Sub: pass
        As = _Sub(); As.X = A.X[band]; As.n = int(band.sum()); Tb = A.T[band[A.T].all(1)]; As.T = remap[Tb]
        def _rm(idv, wv):
            m = idv >= 0; r = np.where(m, remap[np.where(m, idv, 0)], -1); bad = (r < 0) & m
            return np.where(r >= 0, r, 0), np.where(r >= 0, wv, 0.0), ~bad.any(1)
        ids, w, okA = _rm(ids, w)
        gi = gi[okA[gi]]
        log(f"seam-only: A band {As.n} of {A.n} verts (<= {a.freeze_a:.0f} vox of the glue), pinned ring {int(ring.sum())}; glue {len(gi)}")
        A = As
    S = Solver([A, B])
    if a.freeze_a > 0:
        S.pin = (remap[ring], UA_full[ring], 1e4)
    # glue rows: u(B_v) - interp_A(u) = 0
    Ga = sparse_rows(ids[gi], w[gi], S.n, S.off[0])
    Gb = sp.csr_matrix((np.ones(len(gi)), (np.arange(len(gi)), gi + S.off[1])), shape=(len(gi), S.n))
    S.rows_both.append((Gb - Ga, a.glue_w))

    # ---- initial UV: each piece's own grid in voxels; B placed by similarity fit of glue pairs
    UA = UA_full[band] if a.freeze_a > 0 else UA_full
    UBg = B.rc[:, ::-1] * B.step
    tgt = (UA[np.where(ids[gi] >= 0, ids[gi], 0)] * w[gi][..., None]).sum(1)
    src = UBg[gi]
    ms, mt = src.mean(0), tgt.mean(0)
    C = (tgt - mt).T @ (src - ms)
    Uu, sv, Vt = np.linalg.svd(C)
    R = Uu @ Vt
    if np.linalg.det(R) < 0:
        log("WARNING: B's grid is mirrored relative to A; flipping B's columns")
        UBg[:, 0] *= -1
        src = UBg[gi]; ms = src.mean(0); C = (tgt - mt).T @ (src - ms)
        Uu, sv, Vt = np.linalg.svd(C); R = Uu @ Vt
    UB = (UBg - ms) @ R.T + mt
    U = np.concatenate([UA, UB])
    log(f"init: B rotated {np.degrees(np.arctan2(R[1,0], R[0,0])):.1f} deg onto A")

    S.factor()
    U = S.solve(U, a.arap_iters)
    s, det = S.distortion(U)
    log(f"ARAP only: stretch p5/p50/p95 {np.percentile(s[:,1],5):.3f}/{np.median(s.mean(1)):.3f}/"
        f"{np.percentile(s[:,0],95):.3f}, flipped {int((det<=0).sum())}")
    U_arap = U.copy()

    # ---- fibers projected onto each piece
    fib = []
    for pi, P in enumerate([A_full, B]):
        vq = (P.valid_g & bandgrid) if (pi == 0 and a.freeze_a > 0) else P.valid_g
        fr = load_fragments(P.xyz_g[::a.dens, ::a.dens], vq[::a.dens, ::a.dens], a.afv, 24.0)
        rc, ok, depth = project(P.xyz_g, P.valid_g, P.nrm_g, fr["pts"].astype(np.float64), 12.0)
        z = fr["pts"][:, 2]
        ok &= (np.abs(depth) <= a.on_sheet) & (z >= 5062) & (z <= 7440)
        idsf, wf, okf = P.bilinear_rows(rc)
        ok &= okf
        if pi == 0 and a.freeze_a > 0:
            idsf, wf, okb_ = _rm(idsf, wf); ok &= okb_
        if pi == 1:   # B fiber points in the dropped overlap are skipped (A carries them)
            vb = np.where(idsf[:, 0] >= 0, idsf[:, 0], 0)
            ok &= ~near[vb]
        sel = np.flatnonzero(ok)
        order = np.lexsort((fr["seq"][sel], fr["frag"][sel]))
        sel = sel[order]
        blk, seq = fr["frag"][sel], fr["seq"][sel]
        brk = np.r_[True, (blk[1:] != blk[:-1]) | (np.diff(seq) > 3)][:len(sel)]   # empty piece: no runs
        run = np.cumsum(brk) - 1
        fib.append(dict(ids=idsf[sel] + S.off[pi], w=wf[sel], run=run + (max((ff["run"].max() + 1 for ff in fib if len(ff["run"])), default=0))))
        log(f"fibers on piece {pi}: {len(sel)} on-sheet points in {run.max()+1 if len(run) else 0} raw runs")
    F = dict(ids=np.concatenate([f["ids"] for f in fib]), w=np.concatenate([f["w"] for f in fib]),
             run=np.concatenate([f["run"] for f in fib]))

    def fiber_uv(U):
        return (U[F["ids"]] * F["w"][..., None]).sum(1)

    base_L = (list(S.rows_u), list(S.rows_v))
    rep_iters = []
    if len(F["run"]) == 0:
        log("no on-sheet fibres in the solved region: ARAP only")
    for outer in range(a.outer if len(F["run"]) else 0):
        p = fiber_uv(U)
        # run stats
        runs = F["run"]
        _, inv, cnt = np.unique(runs, return_inverse=True, return_counts=True)
        nr = inv.max() + 1
        mean = np.zeros((nr, 2)); np.add.at(mean, inv, p); mean /= cnt[:, None]
        d = p - mean[inv]
        cov = np.zeros((nr, 2, 2)); np.add.at(cov, inv, d[:, :, None] * d[:, None, :])
        ev, evec = np.linalg.eigh(cov)
        main_dir = evec[:, :, 1]
        chord = 4 * np.sqrt(np.maximum(ev[:, 1] / cnt, 0)) * np.sqrt(3)  # ~length for uniform points
        ang = np.degrees(np.arctan2(main_dir[:, 1], main_dir[:, 0])) % 180
        dev_h = np.minimum(ang, 180 - ang)
        dev_v = np.abs(ang - 90)
        use = (cnt >= 6) & (chord >= a.min_run)
        is_h = use & (dev_h <= a.ambig_deg)
        is_v = use & (dev_v <= a.ambig_deg)
        # rows: point - run mean, on v for H runs and u for V runs
        def run_rows(mask):
            keep = mask[inv]
            idx = np.flatnonzero(keep)
            if not len(idx):
                return None
            rid = inv[idx]
            # map run ids to compact
            ur, rinv = np.unique(rid, return_inverse=True)
            m = len(idx)
            Pm = sp.csr_matrix((np.repeat(F["w"][idx], 1).ravel(),
                                (np.repeat(np.arange(m), 4), F["ids"][idx].ravel())), shape=(m, S.n))
            # mean operator: averaging rows of Pm per run
            Avg = sp.csr_matrix((1.0 / cnt[ur][rinv], (rinv, np.arange(m))), shape=(len(ur), m))
            Ex = sp.csr_matrix((np.ones(m), (np.arange(m), rinv)), shape=(m, len(ur)))
            # weight per point ~ step length so long runs dominate equally per voxel
            return (Pm - Ex @ (Avg @ Pm)).tocsr()
        Rh, Rv = run_rows(is_h), run_rows(is_v)
        S.rows_u, S.rows_v = list(base_L[0]), list(base_L[1])
        if Rv is not None:
            S.rows_u.append((Rv, a.fiber_w))
        if Rh is not None:
            S.rows_v.append((Rh, a.fiber_w))
        S.factor()
        U = S.solve(U, a.arap_iters)
        s, det = S.distortion(U)
        p2 = fiber_uv(U)
        res_h = np.abs((p2 - np.zeros(2))[:, 1][is_h[inv]] - (np.bincount(inv, p2[:, 1], nr) / cnt)[inv][is_h[inv]])
        res_v = np.abs(p2[:, 0][is_v[inv]] - (np.bincount(inv, p2[:, 0], nr) / cnt)[inv][is_v[inv]])
        it = dict(outer=outer, runs_h=int(is_h.sum()), runs_v=int(is_v.sum()), runs_skipped=int((use & ~is_h & ~is_v).sum()),
                  res_h_median=float(np.median(res_h)) if len(res_h) else None,
                  res_v_median=float(np.median(res_v)) if len(res_v) else None,
                  stretch_p5=float(np.percentile(s[:, 1], 5)), stretch_p95=float(np.percentile(s[:, 0], 95)),
                  area_p5=float(np.percentile(det, 5)), area_p95=float(np.percentile(det, 95)),
                  flipped=int((det <= 0).sum()))
        rep_iters.append(it)
        log("outer", it)

    # ---- rotate so the row-like fibers are exactly horizontal on average
    p = fiber_uv(U)

    if a.freeze_a > 0:
        UAo = UA_full.copy(); UAo[band] = U[:S.off[1]]
        U = np.concatenate([UAo, U[S.off[1]:]]); A = A_full
        T_res = np.concatenate([A.T, B.T + A.n]); off_res = np.array([0, A.n, A.n + B.n])
    else:
        T_res, off_res = S.T, S.off
    # ---- resample onto regular UV grid
    vpp = 1.0 / a.out_scale
    umin, vmin = U.min(0) - vpp
    Wn, Hn = np.ceil((U.max(0) - U.min(0)) / vpp).astype(int) + 3
    out = np.full((Hn, Wn, 3), np.nan, np.float32)
    srcid = np.zeros((Hn, Wn), np.uint8)
    Xall = np.concatenate([A.X, B.X])
    keepB = np.ones(B.n, bool); keepB[near] = False
    vert_ok = np.concatenate([np.ones(A.n, bool), keepB])
    # B first, then A overwrites (A wins)
    for pi in (1, 0):
        lo, hi = off_res[pi], off_res[pi + 1]
        Tm = T_res[(T_res[:, 0] >= lo) & (T_res[:, 0] < hi)]
        Tm = Tm[vert_ok[Tm].all(1)]
        uv = (U[Tm] - [umin, vmin]) / vpp            # (nt,3,2) in output px (x=u -> col, y=v -> row)
        x0 = np.floor(uv[..., 0].min(1)).astype(int); y0 = np.floor(uv[..., 1].min(1)).astype(int)
        span = int(np.ceil(max((uv[..., 0].max(1) - x0).max(), (uv[..., 1].max(1) - y0).max()))) + 1
        span = min(span, 8)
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
                if not inside.any():
                    continue
                k = np.flatnonzero(inside)
                P3 = l0[k, None] * Xall[Tm[k, 0]] + l1[k, None] * Xall[Tm[k, 1]] + l2[k, None] * Xall[Tm[k, 2]]
                out[py[k], px[k]] = P3
                srcid[py[k], px[k]] = pi + 1
    valid = np.isfinite(out).all(-1)
    rows, cols = np.flatnonzero(valid.any(1)), np.flatnonzero(valid.any(0))
    sl = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    out, valid, srcid = out[sl], valid[sl], srcid[sl]
    if a.rot90 % 4:
        out, valid, srcid = (np.ascontiguousarray(np.rot90(t, a.rot90)) for t in (out, valid, srcid))
    out[~valid] = -1
    os.makedirs(out_dir)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(os.path.join(out_dir, f"{c}.tif"), np.ascontiguousarray(out[..., i]))
    tifffile.imwrite(os.path.join(out_dir, "mask.tif"), (valid * 255).astype(np.uint8))
    np.save(os.path.join(out_dir, "_source_id.npy"), srcid.astype(np.int64))
    meta = {k: v for k, v in A.meta.items() if k not in ("afv_refine",)}
    pts = out[valid]
    meta.update(uuid=a.name, name=a.name, source="flatten_join.py", scale=[a.out_scale, a.out_scale],
                bbox=[pts.min(0).tolist(), pts.max(0).tolist()],
                area_vx2=float(valid.sum() * vpp * vpp),
                joined_from=[os.path.relpath(pa, PATCHES), os.path.relpath(pb, PATCHES)],
                flatten_join=dict(version=VERSION, params=vars(a), iterations=rep_iters,
                                  glue_points=int(glue.sum()), depth_match=seam_rep, b_dropped_overlap=int(near.sum()),
                                  runtime_s=round(time.time() - t0, 1)))
    vs = meta.get("vc_gsfs_params", {}).get("voxelsize", 9.362)
    meta["area_cm2"] = meta["area_vx2"] * (vs * 1e-4) ** 2
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    np.savez_compressed(os.path.join(out_dir, "_flatten_uv.npz"), U=U, U_arap=U_arap, off=S.off)
    log(f"wrote {out_dir}: grid {out.shape[:2]}, {int(valid.sum())} px (A {(srcid==1).sum()}, B {(srcid==2).sum()}), "
        f"{meta['area_cm2']:.1f} cm2, {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
