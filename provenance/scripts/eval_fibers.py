#!/usr/bin/env python3
"""Geometry evaluation for a tifxyz segment against AFV fiber traces (harness metrics a + b).

(a) straightness in the flattened (u,v) image: each fiber trace is projected onto the surface, split into
    gap-free runs, and a straight line is fitted per run.  Reported: perpendicular RMS residual (voxels),
    and angle spread.  Angles are grouped into two direction clusters by k-means on doubled angles (no H/V
    family labels), both globally and per source half and per local tile.
(b) depth: signed distance of trace points from the surface along its normal (voxels), inside the AFV z band.
    A surface that sits on one sheet shows a sharp peak; a flat histogram means fibers from several sheets.

Usage:
  python eval_fibers.py SEG [SEG ...] [--source-id PATH] [--out DIR] [--name LABEL ...]
All segments are compared side by side in one summary.json + summary.md + figures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

AFV_PKG = os.path.expanduser("<WORKDIR>/refinement/v61/afv_refine_v0_6_1/afv_refine_project")
sys.path.insert(0, AFV_PKG)
from afv_refine.afv import AfvDB, collect_fragments  # noqa: E402
from afv_refine.geometry import compute_normals, densify  # noqa: E402
from afv_refine.tifxyz import load_tifxyz  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

AFV_DEFAULT = os.path.expanduser("<WORKDIR>/vesuvius_PHerc1545_z5062-7440_fibers_all.afv")
CACHE = os.path.expanduser("<WORKDIR>/pipeline/cache")
VERSION = "eval_fibers 0.1.0"


# ----------------------------------------------------------------------------------------------- loading
_DB = {}
_KNOWN_AXIS = {"PHerc1545_afv_v2.afv": "xyz"}   # what resolve_axis_order picks for this file (checked 2026-11-24)


def load_fragments(xyz, valid, afv, radius):
    pts = xyz[valid]
    key = hashlib.sha1(pts[::7].tobytes() + f"{afv}{radius}".encode()).hexdigest()[:16]
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, f"frag_{key}.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return {k: z[k] for k in z.files}
    # one AfvDB per process (opening costs ~4 s); AFV_AXIS_ORDER (e.g. xyz, what auto picks for PHerc1545) skips the ~11 s auto-detect
    db = _DB.get(afv)
    if db is None:
        db = _DB[afv] = AfvDB(afv, axis_order=os.environ.get("AFV_AXIS_ORDER") or _KNOWN_AXIS.get(os.path.basename(afv)))
    db.resolve_axis_order((pts.min(0), pts.max(0)))
    fr = collect_fragments(db, pts, radius)
    d = dict(pts=fr.pts, fam=fr.fam, frag=fr.frag, fiber=fr.fiber, seq=fr.seq)
    np.savez_compressed(cp, **d)
    return d


def project(xyz, valid, nrm, pts, max_dist):
    """Sub-pixel (row, col) on the grid and signed normal depth for each point."""
    H, W = valid.shape
    idx = np.flatnonzero(valid.ravel())
    tree = cKDTree(xyz.reshape(-1, 3)[idx])
    d, k = tree.query(pts, distance_upper_bound=max_dist)
    ok = np.isfinite(d)
    k = np.minimum(k, len(idx) - 1)
    flat = idx[k]
    i, j = flat // W, flat % W
    tv = np.gradient(xyz, axis=0)
    tu = np.gradient(xyz, axis=1)
    a, b = tu[i, j].astype(np.float64), tv[i, j].astype(np.float64)
    dlt = pts - xyz[i, j]
    aa, bb, ab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
    ra, rb = (a * dlt).sum(1), (b * dlt).sum(1)
    det = aa * bb - ab * ab
    good = np.isfinite(det) & (det > 1e-9)
    dj = np.where(good, (ra * bb - rb * ab) / np.where(good, det, 1), 0.0)
    di = np.where(good, (rb * aa - ra * ab) / np.where(good, det, 1), 0.0)
    dj, di = np.clip(np.nan_to_num(dj), -1.0, 1.0), np.clip(np.nan_to_num(di), -1.0, 1.0)
    n = nrm[i, j].astype(np.float64)
    depth = ((dlt - dj[:, None] * a - di[:, None] * b) * n).sum(1)
    ok &= np.isfinite(depth)
    rc = np.stack([i + di, j + dj], 1)
    return rc, ok, depth


# ----------------------------------------------------------------------------------------------- runs + lines
def build_runs(fr, rc_vox, ok, sel, jump_vox, min_len_vox):
    """Ordered runs per AFV block, split at jumps in (u,v); keeps runs with chord >= min_len_vox."""
    ids = np.flatnonzero(ok & sel)
    order = np.lexsort((fr["seq"][ids], fr["frag"][ids]))
    ids = ids[order]
    if len(ids) == 0:
        return []
    blk = fr["frag"][ids]
    seq = fr["seq"][ids]
    p = rc_vox[ids]
    step = np.r_[np.inf, np.linalg.norm(np.diff(p, axis=0), axis=1)]
    brk = (np.r_[True, blk[1:] != blk[:-1]]) | (np.r_[True, np.diff(seq) > 3]) | (step > jump_vox)
    starts = np.flatnonzero(brk)
    ends = np.r_[starts[1:], len(ids)]
    runs = []
    for s, e in zip(starts, ends):
        if e - s < 4:
            continue
        q = p[s:e]
        if np.linalg.norm(q[-1] - q[0]) < min_len_vox:
            continue
        runs.append(ids[s:e])
    return runs


def fit_line(q):
    c = q.mean(0)
    u, s, vt = np.linalg.svd(q - c, full_matrices=False)
    d = vt[0]
    perp = (q - c) @ np.array([-d[1], d[0]])
    along = (q - c) @ d
    return c, d, float(np.sqrt(np.mean(perp ** 2))), float(np.ptp(along)), float(np.max(np.abs(perp)))


def axial_kmeans(theta, w, iters=30):
    """Two clusters of axial angles (radians, mod pi) using doubled-angle unit vectors."""
    z = np.exp(2j * theta)
    c = np.array([np.angle(np.sum(w * z)) / 2, np.angle(np.sum(w * z)) / 2 + np.pi / 2])
    for _ in range(iters):
        dist = np.abs(np.angle(z[:, None] / np.exp(2j * c[None, :])))
        lab = np.argmin(dist, 1)
        newc = c.copy()
        for k in range(2):
            m = lab == k
            if m.any():
                newc[k] = np.angle(np.sum(w[m] * z[m])) / 2
        if np.allclose(newc, c):
            break
        c = newc
    out = []
    for k in range(2):
        m = lab == k
        if not m.any():
            out.append(dict(center_deg=float(np.degrees(c[k]) % 180), weight=0.0, spread_deg=None, n=0))
            continue
        R = np.abs(np.sum(w[m] * z[m])) / np.sum(w[m])
        circ_std = np.sqrt(max(-2 * np.log(min(max(R, 1e-12), 1.0)), 0.0)) / 2          # back to single-angle radians
        out.append(dict(center_deg=float(np.degrees(c[k]) % 180), weight=float(w[m].sum() / w.sum()),
                        spread_deg=float(np.degrees(circ_std)), n=int(m.sum())))
    out.sort(key=lambda r: -r["weight"])
    return out, lab


# ----------------------------------------------------------------------------------------------- per segment
def evaluate(seg, afv, source_id=None, radius=24.0, on_sheet=6.0, dens=4, tile_vox=400.0, min_len_vox=60.0):
    t0 = time.time()
    S = load_tifxyz(seg)
    scale = float(S.meta.get("scale", [0.05, 0.05])[0])
    vox_per_px = 1.0 / scale
    valid = S.in_mask
    xyz_f, valid_f, _ = densify(S.xyz, S.valid, valid, dens)
    valid_f &= np.isfinite(xyz_f).all(-1)
    nrm, _ = compute_normals(xyz_f, valid_f, smooth_sigma=2.0)
    fr = load_fragments(S.xyz, valid, afv, radius)
    rc_f, ok, depth = project(xyz_f, valid_f, nrm, fr["pts"].astype(np.float64), radius)
    # only grid cells that are in the (coarse) mask
    rc = rc_f / dens
    ri = np.clip(np.round(rc[:, 0]).astype(int), 0, valid.shape[0] - 1)
    ci = np.clip(np.round(rc[:, 1]).astype(int), 0, valid.shape[1] - 1)
    ok &= valid[ri, ci]
    z = fr["pts"][:, 2]
    band = (z >= 5062) & (z <= 7440)
    ok &= band
    rc_vox = rc * vox_per_px
    src = None
    if source_id is not None and os.path.exists(source_id):
        sid = np.load(source_id)
        if sid.shape == valid.shape:
            src = sid[ri, ci]

    # ---- (b) depth
    dd = depth[ok]
    hist, edges = np.histogram(dd, bins=np.arange(-radius, radius + 1e-6, 1.0))
    mode = float(edges[np.argmax(hist)] + 0.5)
    frac_mode2 = float(np.mean(np.abs(dd - mode) <= 2.0)) if len(dd) else 0.0
    frac_zero2 = float(np.mean(np.abs(dd) <= 2.0)) if len(dd) else 0.0
    # uniform reference for +-2 vox window = 5/(2*radius)
    peak_ratio = frac_mode2 / (5.0 / (2 * radius))
    # per-cell coverage of on-sheet fibers (|depth|<=on_sheet)
    cov = np.zeros(valid.shape, bool)
    on = ok & (np.abs(depth) <= on_sheet)
    cov[ri[on], ci[on]] = True
    depth_rep = dict(n_points=int(ok.sum()), mode_vox=mode, median_vox=float(np.median(dd)) if len(dd) else None,
                     frac_within2_of_mode=frac_mode2, frac_within2_of_zero=frac_zero2,
                     peak_over_uniform=float(peak_ratio),
                     frac_mask_cells_with_onsheet_fiber=float(cov[valid].mean()),
                     hist=hist.tolist(), hist_edges=[float(edges[0]), float(edges[-1])])

    # ---- (a) straightness, on-sheet points only
    runs = build_runs(fr, rc_vox, ok, np.abs(depth) <= on_sheet, jump_vox=3 * vox_per_px / dens * 2,
                      min_len_vox=min_len_vox)
    R = []
    for r in runs:
        q = rc_vox[r][:, ::-1]                      # (u=col, v=row) in voxels
        c, d, rms, L, mx = fit_line(q)
        th = np.arctan2(d[1], d[0]) % np.pi
        R.append((c[0], c[1], th, rms, L, mx, len(r), -1 if src is None else int(np.bincount(src[r]).argmax())))
    R = np.array(R) if R else np.zeros((0, 8))
    straight = dict(n_runs=int(len(R)))
    if len(R):
        w = R[:, 4]
        clusters, lab = axial_kmeans(R[:, 2], w)
        straight.update(
            rms_median_vox=float(np.median(R[:, 3])),
            rms_lenweighted_vox=float(np.sum(R[:, 3] * w) / w.sum()),
            rms_per_100vox_median=float(np.median(R[:, 3] / R[:, 4] * 100)),
            len_median_vox=float(np.median(R[:, 4])),
            global_clusters=clusters)
        # per source half
        per_src = {}
        if src is not None:
            for s in np.unique(R[:, 7]).astype(int):
                m = R[:, 7] == s
                if m.sum() >= 10:
                    cl, _ = axial_kmeans(R[m, 2], w[m])
                    per_src[str(s)] = dict(n_runs=int(m.sum()), rms_median_vox=float(np.median(R[m, 3])), clusters=cl)
        straight["per_source"] = per_src
        # local tiles: per tile, the direction of each global cluster's members -> how much the frame drifts
        tu = np.floor(R[:, 0] / tile_vox).astype(int)
        tv = np.floor(R[:, 1] / tile_vox).astype(int)
        loc = []
        for key in set(zip(tu, tv)):
            m = (tu == key[0]) & (tv == key[1])
            row = [key[0], key[1], int(m.sum())]
            for k in range(2):
                mk = m & (lab == k)
                if mk.sum() >= 4:
                    zz = np.sum(w[mk] * np.exp(2j * R[mk, 2]))
                    Rk = np.abs(zz) / w[mk].sum()
                    row += [float(np.degrees(np.angle(zz) / 2) % 180),
                            float(np.degrees(np.sqrt(max(-2 * np.log(min(max(Rk, 1e-12), 1.0)), 0)) / 2))]
                else:
                    row += [np.nan, np.nan]
            loc.append(row)
        if loc:
            L_ = np.array(loc, float)
            gc = [np.radians(c["center_deg"]) for c in clusters]
            loc_rep = dict(n_tiles=len(loc), tile_vox=tile_vox)
            # global clusters were sorted by weight; lab indices refer to pre-sort order -> recover via center match
            for k in range(2):
                d_ = L_[:, 3 + 2 * k]
                g = np.isfinite(d_)
                if g.sum() < 2:
                    continue
                zc = np.exp(2j * np.radians(d_[g]))
                Rl = np.abs(zc.mean())
                ctr = np.degrees(np.angle(zc.mean()) / 2) % 180
                loc_rep[f"family_dir{ctr:.0f}"] = dict(
                    n_tiles=int(g.sum()), within_tile_spread_median_deg=float(np.nanmedian(L_[g, 4 + 2 * k])),
                    drift_across_tiles_deg=float(np.degrees(np.sqrt(max(-2 * np.log(min(Rl, 1.0)), 0)) / 2)),
                    drift_p90_deg=float(np.percentile(np.degrees(np.abs(np.angle(zc / zc.mean() * Rl) / 2)), 90)))
            straight["local"] = loc_rep
    # ---- local depth peakiness: per tile histogram of depth, peak (±2 vox) over uniform
    tu = np.floor(rc_vox[:, 1] / tile_vox).astype(int)
    tv = np.floor(rc_vox[:, 0] / tile_vox).astype(int)
    pk, offs = [], []
    for key in set(zip(tu[ok], tv[ok])):
        m = ok & (tu == key[0]) & (tv == key[1])
        if m.sum() < 300:
            continue
        h, e = np.histogram(depth[m], bins=np.arange(-radius, radius + 1e-6, 1.0))
        hs = np.convolve(h, np.ones(5), "same")
        pk.append(hs.max() / (h.sum() * 5 / len(h)))
        offs.append(e[np.argmax(hs)] + 0.5)
    if pk:
        depth_rep.update(local_peak_over_uniform_median=float(np.median(pk)),
                         local_mode_median_vox=float(np.median(offs)),
                         local_mode_iqr_vox=float(np.subtract(*np.percentile(offs, [75, 25]))), local_n_tiles=len(pk))
    return dict(segment=os.path.abspath(seg), grid=list(valid.shape), scale=scale, vox_per_px=vox_per_px,
                params=dict(radius=radius, on_sheet=on_sheet, densify=dens, tile_vox=tile_vox, min_len_vox=min_len_vox),
                depth=depth_rep, straightness=straight, runtime_s=round(time.time() - t0, 1),
                _plot=dict(rc_vox=rc_vox, ok=ok, depth=depth, runs=runs, R=R, valid=valid, vox=vox_per_px, on_sheet=on_sheet))


# ----------------------------------------------------------------------------------------------- figures
def figures(results, names, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    n = len(results)
    fig, ax = plt.subplots(2, n, figsize=(7 * n, 12), squeeze=False)
    for k, (res, nm) in enumerate(zip(results, names)):
        p = res["_plot"]
        a = ax[0, k]
        H, W = p["valid"].shape
        a.imshow(p["valid"], cmap="gray", vmin=0, vmax=3, extent=(0, W * p["vox"], H * p["vox"], 0))
        R = p["R"]
        if len(R):
            th = R[:, 2]
            cl = res["straightness"]["global_clusters"]
            c0 = np.radians(cl[0]["center_deg"])
            dev = np.degrees(np.abs(np.angle(np.exp(2j * (th - c0))) / 2))   # 0..90 from dominant direction
            segs = [p["rc_vox"][r][:, ::-1] for r in p["runs"]]
            lc = LineCollection(segs, array=dev, cmap="coolwarm", clim=(0, 90), linewidths=0.6)
            a.add_collection(lc)
            plt.colorbar(lc, ax=a, fraction=0.03, label="deg from dominant direction")
        s = res["straightness"]
        a.set_title(f"{nm}\nruns={s.get('n_runs')}  rms med={s.get('rms_median_vox', float('nan')):.2f} vox")
        a.set_xlabel("u (vox)"); a.set_ylabel("v (vox)")
        b = ax[1, k]
        h = np.array(res["depth"]["hist"])
        e0 = res["depth"]["hist_edges"][0]
        b.bar(np.arange(len(h)) + e0 + 0.5, h / max(h.sum(), 1), width=1.0)
        d = res["depth"]
        b.set_title(f"depth from surface (vox): mode {d['mode_vox']:+.1f}, "
                    f"within±2 of mode {100*d['frac_within2_of_mode']:.0f}%  peak/uniform {d['peak_over_uniform']:.2f}")
        b.axvline(0, color="k", lw=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "eval_fibers.png"), dpi=110)
    plt.close(fig)


def _fam(r, k, field):
    loc = r["straightness"].get("local", {})
    fams = sorted([(k_, v) for k_, v in loc.items() if k_.startswith("family_dir")], key=lambda t: -t[1]["n_tiles"])
    if len(fams) <= k:
        return None
    return fams[k][1][field]


def summary_md(results, names):
    rows = [("runs ≥ min length", lambda r: r["straightness"].get("n_runs")),
            ("straightness rms median (vox)", lambda r: r["straightness"].get("rms_median_vox")),
            ("straightness rms len-weighted (vox)", lambda r: r["straightness"].get("rms_lenweighted_vox")),
            ("rms per 100 vox of length", lambda r: r["straightness"].get("rms_per_100vox_median")),
            ("dominant dir (deg)", lambda r: r["straightness"]["global_clusters"][0]["center_deg"] if r["straightness"].get("global_clusters") else None),
            ("dominant cluster spread, global (deg)", lambda r: r["straightness"]["global_clusters"][0]["spread_deg"] if r["straightness"].get("global_clusters") else None),
            ("dominant cluster weight", lambda r: r["straightness"]["global_clusters"][0]["weight"] if r["straightness"].get("global_clusters") else None),
            ("len median (vox)", lambda r: r["straightness"].get("len_median_vox")),
            ("fam A within-tile spread (deg)", lambda r: _fam(r, 0, "within_tile_spread_median_deg")),
            ("fam A drift across tiles (deg)", lambda r: _fam(r, 0, "drift_across_tiles_deg")),
            ("fam B within-tile spread (deg)", lambda r: _fam(r, 1, "within_tile_spread_median_deg")),
            ("fam B drift across tiles (deg)", lambda r: _fam(r, 1, "drift_across_tiles_deg")),
            ("depth mode (vox)", lambda r: r["depth"]["mode_vox"]),
            ("depth within ±2 of mode", lambda r: r["depth"]["frac_within2_of_mode"]),
            ("depth peak / uniform", lambda r: r["depth"]["peak_over_uniform"]),
            ("local depth peak / uniform (median tile)", lambda r: r["depth"].get("local_peak_over_uniform_median")),
            ("local depth mode median (vox)", lambda r: r["depth"].get("local_mode_median_vox")),
            ("local depth mode IQR (vox)", lambda r: r["depth"].get("local_mode_iqr_vox")),
            ("mask cells with on-sheet fiber", lambda r: r["depth"]["frac_mask_cells_with_onsheet_fiber"])]
    out = ["| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for lbl, f in rows:
        vals = []
        for r in results:
            v = f(r)
            vals.append("—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))
        out.append(f"| {lbl} | " + " | ".join(vals) + " |")
    for r, nm in zip(results, names):
        ps = r["straightness"].get("per_source") or {}
        for s, v in ps.items():
            cl = v["clusters"]
            out.append(f"\n{nm} source {s}: runs {v['n_runs']}, rms med {v['rms_median_vox']:.2f} vox, "
                       f"dominant dir {cl[0]['center_deg']:.0f}° (spread {cl[0]['spread_deg']:.1f}°, w {cl[0]['weight']:.2f}), "
                       f"second {cl[1]['center_deg']:.0f}°")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segments", nargs="+")
    ap.add_argument("--name", nargs="*")
    ap.add_argument("--source-id", help="_source_id.npy (same grid as the segments); default: <seg>/_source_id.npy")
    ap.add_argument("--afv", default=AFV_DEFAULT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--radius", type=float, default=24.0)
    ap.add_argument("--on-sheet", type=float, default=6.0)
    ap.add_argument("--min-len", type=float, default=60.0)
    a = ap.parse_args()
    names = a.name or [os.path.basename(os.path.normpath(s)) for s in a.segments]
    os.makedirs(a.out, exist_ok=True)
    res = []
    for s, nm in zip(a.segments, names):
        sid = a.source_id or os.path.join(s, "_source_id.npy")
        print(f"[eval] {nm}: {s}", flush=True)
        r = evaluate(s, a.afv, sid, radius=a.radius, on_sheet=a.on_sheet, min_len_vox=a.min_len)
        print(f"[eval]   done in {r['runtime_s']} s", flush=True)
        res.append(r)
    figures(res, names, a.out)
    md = summary_md(res, names)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(dict(version=VERSION, names=names,
                       results=[{k: v for k, v in r.items() if k != "_plot"} for r in res]), f, indent=1)
    print(md)


if __name__ == "__main__":
    main()
