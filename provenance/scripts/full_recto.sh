#!/usr/bin/env bash
# full_recto.sh SEG : Qual v2 on a 129-layer slab of patches/SEG -> recto depth (+-6 and +-16) -> recto-locked tifxyz SEG_r6 / SEG_r16
# -> 3-panel view (surface | +-6 lock | +-16 lock). Also exports the 3D viewer data. No ink. Log /workspace/fr_SEG/log
S=$1; O=/workspace/fr_$S; mkdir -p $O; L=$O/log; PY=/workspace/ft/villa/vesuvius/.venv/bin/python; P=/workspace/patches; K=/workspace/pkg; cd /workspace
BIN=/workspace/ft/villa/volume-cartographer/build/ci-release-gcc/bin; VOL=20250821151648-9.362um-1.2m-113keV-masked.zarr
$PY $K/mesh_export.py $P/$S /workspace/d120/ct_$S.zarr $O/mesh 2 9 >> $L 2>&1 && echo "$(date +%T) MESH_DONE" >> $L &
$BIN/vc_render_tifxyz --volume /workspace/vcache/PHerc1545.zarr --remote-url s3://vesuvius-challenge-open-data/PHerc1545/volumes/$VOL/ --segmentation $P/$S --zarr-output $O/slab129.zarr --scale 1 --group-idx 0 --num-slices 129 --cache-gb 32 --voxel-size 9.362 --voxel-unit micrometer > $O/render.log 2>&1
echo "$(date +%T) slab done" >> $L
for g in 0 1; do OMP_NUM_THREADS=8 $PY $K/v2_infer.py $O/slab129.zarr $O/v2prob.zarr $g $g 2 96 > $O/infer_$g.log 2>&1 & sleep 3; done; wait
echo "$(date +%T) v2 done" >> $L
for w in 6 16; do
  $PY $K/v2_recto.py $O/v2prob.zarr $O/slab129.zarr - $O/v2r$w $w 6 >> $L 2>&1
  if [ $w = 6 ]; then a="3 4 6"; else a="4 1.0 12"; fi
  $PY $K/dense_lock.py $P/$S $O/v2r${w}_depth.npy $O/slab129.zarr $P/${S}_r$w $O/lock$w.jpg $a >> $L 2>&1
done
$PY - >> $L 2>&1 <<EOF
import cv2, numpy as np
a = cv2.imread("$O/lock6.jpg", 0); b = cv2.imread("$O/lock16.jpg", 0); w = (a.shape[1] - 20) // 2
for nm, im in (("surface", a[:, :w]), ("recto6", a[:, w + 20:]), ("recto16", b[:, w + 20:])):
    f = 4500 / im.shape[1]; cv2.imwrite(f"/workspace/views/fr_${S}_{nm}.jpg", cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("views written", a.shape)
EOF
echo "$(date +%T) FR_DONE" >> $L
