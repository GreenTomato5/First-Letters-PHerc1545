# texture_score.py RENDER.zarr VOXPERPX OUT.npy [L0 L1] : papyrus-grid score per tile of a CT surface render.
# Papyrus at the surface shows straight fibres in two roughly orthogonal directions -> band-pass FFT energy concentrated in
# two narrow orientation peaks. Swirls / crushed / off-sheet surfaces spread energy over all orientations.
# score = energy within +-12 deg of the strongest orientation and of that +90 deg, over total band energy (uniform ~0.27).
import sys, numpy as np, zarr
z, vpp, out = sys.argv[1], float(sys.argv[2], ), sys.argv[3]; a = zarr.open(z, mode='r')['0']; n = a.shape[0]
l0, l1 = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (n // 2 - 2, n // 2 + 2)
m = np.asarray(a[l0:l1 + 1]).astype(np.float32).mean(0)
T = int(round(160 / vpp)); T += T % 2; H, W = m.shape; ny, nx = H // T, W // T
fy = np.fft.fftfreq(T)[:, None]; fx = np.fft.fftfreq(T)[None, :]; r = np.hypot(fy, fx) / vpp   # cycles per voxel
band = (r > 1 / 60) & (r < 1 / 6); ang = (np.degrees(np.arctan2(fy, fx)) % 180)[band]
bins = np.arange(0, 181, 4); win = np.hanning(T)[:, None] * np.hanning(T)[None, :]
S = np.full((ny, nx), np.nan, np.float32)
for i in range(ny):
    for j in range(nx):
        t = m[i * T:(i + 1) * T, j * T:(j + 1) * T]
        if (t > 0).mean() < 0.9: continue
        t = (t - t.mean()) * win; P = np.abs(np.fft.fft2(t)) ** 2; e = P[band]
        h, _ = np.histogram(ang, bins, weights=e); h = np.convolve(np.r_[h[-3:], h, h[:3]], np.ones(3) / 3, 'same')[3:-3]
        k = int(np.argmax(h)); nb = len(h); idx = lambda c: [(c + d) % nb for d in range(-3, 4)]
        S[i, j] = (h[idx(k)].sum() + h[idx(k + nb // 2)].sum()) / max(h.sum(), 1e-9)
np.save(out, S); v = S[np.isfinite(S)]; print(out, 'tile px', T, 'tiles', v.size, 'p10/50/90', np.round(np.percentile(v, [10, 50, 90]), 3))
