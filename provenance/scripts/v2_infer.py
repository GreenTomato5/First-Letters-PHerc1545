# v2_infer.py SLAB.zarr OUT.zarr GPU SHARD NSHARDS [STRIDE=96]
# Qual's AFV v2 fibre model on a flattened slab (layers x rows x cols, 1 vox/px, layer = depth along the surface normal).
# The slab is fed in a scroll-like orientation: model Z = render cols (~ scroll axis), Y = render rows (~ around the scroll),
# X = layers (~ sheet normal), so sheets stand like they do in the raw CT. 128^3 patches over layers 0..127, Gaussian-weighted
# blending, bf16. Output OUT.zarr: uint8 probability x255, shape (2, layers, rows, cols): [0] = vertical family, [1] = horizontal family
# (the model's families). Each shard writes its own block of render rows.
import sys, time, numpy as np, zarr, torch
sys.path.insert(0, '/workspace/qual/model')
from model import load_model
zf, of, gpu, sh, nsh = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); ST = int(sys.argv[6]) if len(sys.argv) > 6 else 96
P = 128; dev = f'cuda:{gpu}'
A = zarr.open(zf, mode='r')['0']; L, R, C = A.shape
if sh == 0:
    zarr.open(of, mode='w', shape=(2, P, R, C), chunks=(1, P, 128, 128), dtype='u1')
else:
    while True:
        try: zarr.open(of, mode='r'); break
        except Exception: time.sleep(2)
O = zarr.open(of, mode='r+')
model = load_model('/workspace/qual/model', dev)
g = np.exp(-0.5 * ((np.arange(P) - (P - 1) / 2) / (P / 8)) ** 2).astype(np.float32); W3 = torch.tensor(g[:, None, None] * g[None, :, None] * g[None, None, :], device=dev)
# global normalisation over valid voxels (sampled)
smp = np.asarray(A[::8, ::16, ::16]).astype(np.float32); v = smp[smp > 0]; MEAN, STD = float(v.mean()), float(max(v.std(), 10))
cuts = [0] + [int(round(R * k / nsh / 128)) * 128 for k in range(1, nsh)] + [R]; r0, r1 = cuts[sh], cuts[sh + 1]   # chunk-aligned so shards never write the same zarr chunk
def starts(n): s = list(range(0, max(n - P, 0) + 1, ST)); s += [n - P] if s[-1] != n - P else []; return s
# process in row bands of height P so memory stays bounded
rs = [r for r in starts(R) if r + P > r0 and r < r1]
t0 = time.time(); done = 0
for ri, r in enumerate(rs):
    band = np.asarray(A[0:P, r:r + P, :]).astype(np.float32)                  # (P layers, P rows, C)
    acc = torch.zeros((2, P, P, C), device=dev); wsum = torch.zeros((P, P, C), device=dev)
    for c in starts(C):
        blk = band[:, :, c:c + P]
        if (blk > 0).mean() < 0.05: continue
        x = torch.from_numpy(np.ascontiguousarray(blk.transpose(2, 1, 0))).to(dev)    # (Z=cols, Y=rows, X=layers)
        x = ((x - MEAN) / STD)[None, None]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            pr = torch.softmax(model(x)['seg'].float(), 1)[0, 1:3]               # (2, Z, Y, X) vertical, horizontal
        pr = pr.permute(0, 3, 2, 1)                                             # -> (2, layers, rows, cols)
        acc[:, :, :, c:c + P] += pr * W3.permute(2, 1, 0); wsum[:, :, c:c + P] += W3.permute(2, 1, 0); done += 1
    out = (acc / wsum.clamp_min(1e-6) * 255).clamp(0, 255).byte().cpu().numpy()
    # write only the rows this shard owns (bands overlap; the owner of a row writes the band whose centre is closest)
    lo, hi = max(r, r0), min(r + P, r1)
    if ri + 1 < len(rs): hi = min(hi, (r + P // 2 + rs[ri + 1] + P // 2) // 2) if rs[ri + 1] < r + P else hi
    if ri > 0 and rs[ri - 1] + P > r: lo = max(lo, (rs[ri - 1] + P // 2 + r + P // 2) // 2)
    if hi > lo: O[:, :, lo:hi, :] = out[:, :, lo - r:hi - r, :]
    print(f'shard {sh} band {ri + 1}/{len(rs)} rows {lo}-{hi} patches {done} {time.time() - t0:.0f}s', flush=True)
print('V2_SHARD_DONE', sh, flush=True)
