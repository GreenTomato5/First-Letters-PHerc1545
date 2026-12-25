#!/usr/bin/env bash
# studio_run.sh SEG TOP GPU : Studio soft-loss model (priyankaranke/vesuvius-studio-multiscroll-cpt, release studio-softloss-20261023,
# EMA weights, sha256 96b32628...) on q6_SEG/render36.zarr. Studio's depth order = render planes 23 down to 8 of a 31-plane render
# (surface 15), i.e. surface+8 .. surface-7 descending; here render36 has the surface at 18, so planes TOP down to TOP-15
# (TOP=26 = Studio's own choice; 28 = 2 layers deeper). Inference as released: --stride 64 --blend hann, bf16.
# Output q6_SEG/studio_t<TOP>.npy + .tif (uint8 x255) + views/SEG_studio_t<TOP>.jpg. Log /workspace/studio.log
S=$1; T=$2; G=$3; Q=/workspace/q6_$S; PY=/workspace/ft/villa/vesuvius/.venv/bin/python; L=/workspace/studio.log
until grep -q DL_DONE /workspace/ckpt/studio/sha.txt 2>/dev/null; do sleep 20; done
until [ -f $Q/render36.zarr/0/.zarray ] && ls $Q/v3_s6.tif > /dev/null 2>&1; do sleep 30; done
OPENBLAS_NUM_THREADS=1 $PY - "$Q" "$T" <<'PY'
import sys, numpy as np, zarr
q, t = sys.argv[1], int(sys.argv[2]); a = zarr.open(f"{q}/render36.zarr", mode="r")["0"]
v = np.asarray(a[t - 15:t + 1])[::-1]           # planes t, t-1, ..., t-15
np.save(f"{q}/studio_in_t{t}.npy", np.ascontiguousarray(v.astype(np.uint8))); print("input", v.shape, flush=True)
PY
cd /workspace/studio/studio-multiscroll-cpt-20261023/hf
CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 $PY inference.py --input $Q/studio_in_t$T.npy --output $Q/studio_t$T.npy --checkpoint /workspace/ckpt/studio/studio-softloss-20261023-ema.safetensors --device cuda --batch-size 16 --stride 64 --blend hann > $Q/studio_t$T.log 2>&1
rm -f $Q/studio_in_t$T.npy
$PY -c "
import numpy as np, tifffile; p = np.load('$Q/studio_t$T.npy'); tifffile.imwrite('$Q/studio_t$T.tif', (np.clip(p, 0, 1) * 255).astype(np.uint8))"
$PY /workspace/pkg/win_view.py $Q/studio_t$T.tif /workspace/views/${S}_studio_t$T.jpg 3000
echo "$(date +%T) STUDIO_DONE $S t$T $(tail -1 $Q/studio_t$T.log | cut -c1-120)" >> $L
