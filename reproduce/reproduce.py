#!/usr/bin/env python3
"""reproduce.py : rebuild the submission-2 images from the submitted mesh.

    python reproduce.py --out WORKDIR [--volume LOCAL_ZARR_CACHE] [--render EXISTING_render36.zarr] [--device cuda|cpu]
                        [--villa PATH_TO_villa/vesuvius] [--vc-render vc_render_tifxyz] [--cache-gb 32] [--verify]

Steps (each skipped if its output already exists in WORKDIR):
 1. render  vc_render_tifxyz on ../submission/mesh/PHerc1545_text_surface_02: 36 layers, layer 18 = surface, scale 1
            (same command as for the submission; streams the PHerc1545 scan from the public S3 bucket into --volume).
 2. v3      reader-v3 (original weights, models/reader-v3.pth, downloaded by the Docker build) with villa `vesuvius.ink_detection.inference.infer`, windows 6, 7, 8, 9:
            17 layers from that layer, read in reverse, overlap 0.5, Hann blending, batch 8 -> WORKDIR/v3_s<w>.tif
 3. studio  Studio soft-loss (release studio-softloss-20261023, EMA weights) with the released inference.py (studio_hf/), planes
            t, t-1, ..., t-15 of the render for t = 24 and 26, stride 64, Hann, batch 16 -> WORKDIR/studio_t<t>.tif (uint8, x255)
 4. build   build_submission.py (the submission's image recipe) -> WORKDIR/images/
 5. verify  (--verify) compare WORKDIR/images/ with ../submission/ (submission image, supplemental PNGs, ink map).
Model files are checked against the SHA-256 sums in models.json before use; neither is in this folder (the Docker build downloads both).
"""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np, tifffile

HERE = Path(__file__).resolve().parent; SUB = HERE.parent / 'submission'
MESH = SUB / 'mesh' / 'PHerc1545_text_surface_02'
VOL_URL = 's3://vesuvius-challenge-open-data/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/'
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--models-dir', default=str(HERE / 'models'))
ap.add_argument('--volume', default=os.path.expanduser('~/vcache/PHerc1545.zarr')); ap.add_argument('--render', default=None)
ap.add_argument('--vc-render', default='vc_render_tifxyz'); ap.add_argument('--python', default=sys.executable)
ap.add_argument('--villa', default=None, help='path to villa/vesuvius (uv env with the models extra); default: python already has vesuvius')
ap.add_argument('--device', default='cuda'); ap.add_argument('--cache-gb', default='32', help='renderer chunk cache (does not change the output; keep below the available RAM)'); ap.add_argument('--verify', action='store_true'); a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True); MOD = Path(a.models_dir)
spec = json.load(open(HERE / 'models.json'))

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()

for m in spec['models'].values():
    p = MOD / m['file']
    if not p.exists(): sys.exit(f'missing model {p} ({m["source"]})')
    if sha(p) != m['sha256']: sys.exit(f'checksum mismatch for {p}')
print('models ok', flush=True)

# 1. render
R = Path(a.render) if a.render else OUT / 'render36.zarr'
if not R.exists():
    subprocess.check_call([a.vc_render, '--volume', a.volume, '--remote-url', VOL_URL, '--segmentation', str(MESH), '--zarr-output', str(R),
                           '--scale', '1', '--group-idx', '0', '--num-slices', '36', '--cache-gb', str(a.cache_gb), '--voxel-size', '9.362', '--voxel-unit', 'micrometer'])
print('render', R, flush=True)

# 2. reader-v3, windows 6-9
for w in (6, 7, 8, 9):
    o = OUT / f'v3_s{w}.tif'
    if not o.exists():
        subprocess.check_call([a.python, '-m', 'vesuvius.ink_detection.inference.infer', str(R.resolve()), str((MOD / spec['models']['reader_v3']['file']).resolve()),
                               str(o.resolve()), '--overlap', '0.5', '--blend-mode', 'hann', '--batch-size', '8', '--num-workers', '10',
                               '--direction', 'reverse', '--layer-start', str(w), '--layer-end', str(w + 17)], cwd=a.villa or None)
    print('reader-v3 window', w, flush=True)

# 3. Studio, placements t24 and t26
for t in (24, 26):
    o = OUT / f'studio_t{t}.tif'
    if not o.exists():
        import zarr
        arr = zarr.open(str(R), mode='r')['0']; inp = OUT / f'studio_in_t{t}.npy'; npy = OUT / f'studio_t{t}.npy'
        np.save(inp, np.ascontiguousarray(np.asarray(arr[t - 15:t + 1])[::-1].astype(np.uint8)))          # planes t, t-1, ..., t-15
        subprocess.check_call([a.python, 'inference.py', '--input', str(inp.resolve()), '--output', str(npy.resolve()),
                               '--checkpoint', str((MOD / spec['models']['studio']['file']).resolve()), '--device', a.device, '--batch-size', '16',
                               '--stride', '64', '--blend', 'hann'], cwd=str(HERE / 'studio_hf'))
        tifffile.imwrite(o, (np.clip(np.load(npy), 0, 1) * 255).astype(np.uint8)); inp.unlink(); npy.unlink()
    print('studio t', t, flush=True)

# 4. build
IMG = OUT / 'images'
subprocess.check_call([a.python, str(HERE / 'build_submission.py'), '--render', str(R), '--v3', str(OUT), '--studio', str(OUT), '--out', str(IMG)])

# 5. verify
if a.verify:
    import cv2
    files = ['PHerc1545_text_surface_02.png'] + [f'supplemental/{f}' for f in ('01_ink_mean_v3_studio_1cm.png', '02_reader-v3_mean_w6-9_1cm.png',
             '02b_studio_mean_t24-26_1cm.png', '04_CT_max8-18_1cm.png', '04b_CT_mean6-22_1cm.png')]
    for f in files:
        x = cv2.imread(str(IMG / f)).astype(int); y = cv2.imread(str(SUB / f)).astype(int); d = np.abs(x - y)
        print(f'{f:45s} ' + ('identical' if not d.any() else f'max diff {d.max()} / 255, differing pixels {(d.max(2) > 0).mean() * 100:.3f} %'))
    x = tifffile.imread(IMG / 'supplemental' / 'ink_mean_v3_studio.tif').astype(int); y = tifffile.imread(SUB / 'supplemental' / 'ink_mean_v3_studio.tif').astype(int)
    d = np.abs(x - y); print(f'{"supplemental/ink_mean_v3_studio.tif":45s} ' + ('identical' if not d.any() else f'max diff {d.max()} / 255, differing pixels {(d > 0).mean() * 100:.3f} %'))
