#!/usr/bin/env bash
# post3.sh BASE OUTTAG TAG... : unattended version of post2.sh. When seeds_TAG/log say SEEDS_DONE: clean every grow against BASE
# (dense_clean: texture >= 0.45, other-wrap cut, un-mirror; CLEANP pieces in parallel, default 8), montage; seam-only merge
# (flatten_join_seam.py --freeze-a 400, fibre query limited to the seam band) of pieces touching BASE (>= MINCON, default 0.03 cm2)
# that add >= MINNEW (default 0.15) cm2, largest first. A join with > FLIPMAX (300) folded triangles is rejected (moved to
# post_OUTTAG/rejected/) and the chain continues without it. No per-join renders: one full CT of the final result, then
# piece_views.py makes every piece's before/after (views/OUTTAG_jK_added.jpg) and views/OUTTAG_pieces.jpg from it. Candidates only; BASE is never modified. Log /workspace/post_OUTTAG/log, last line "POST_DONE <result>".
B=$1; OT=$2; shift 2; TAGS="$@"; O=/workspace/post_$OT; mkdir -p $O/logs $O/rejected; L=$O/log; PY=/workspace/ft/villa/vesuvius/.venv/bin/python
P=/workspace/patches; K=/workspace/pkg; cd /workspace; FLIPMAX=${FLIPMAX:-300}; CLEANP=${CLEANP:-8}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
BIN=/workspace/ft/villa/volume-cartographer/build/ci-release-gcc/bin; VOL=20250821151648-9.362um-1.2m-113keV-masked.zarr
R() { $BIN/vc_render_tifxyz --volume /workspace/vcache/PHerc1545.zarr --remote-url s3://vesuvius-challenge-open-data/PHerc1545/volumes/$VOL/ --segmentation $P/$1 --zarr-output $2 --scale $3 --group-idx 0 --num-slices 11 --cache-gb 24 --voxel-size 9.362 --voxel-unit micrometer > $O/logs/ct_$1_$3.log 2>&1; }
for T in $TAGS; do while ! grep -q SEEDS_DONE seeds_$T/log 2>/dev/null; do sleep 60; done; done
echo "$(date +%T) grows done ($TAGS); cleaning against $B ($CLEANP parallel)" >> $L
# one clean job per grow: "TAG SEED DIR"; reuse earlier cleans against the same base (marker file)
: > $O/clean_jobs.txt
for T in $TAGS; do for d in seeds_$T/patches/s*/*/; do [ -f $d/x.tif ] || continue; s=$(basename $(dirname $d))
  M=$P/${T}c_$s/.cleaned_against_$B
  if [ -f $M ]; then cat $M >> $L; else echo "$T $s ${d%/}" >> $O/clean_jobs.txt; fi
done; done
# base points/normals cache is built once by the first job, then the rest run in parallel
clean_one() { T=$1; s=$2; d=$3; M=$P/${T}c_$s/.cleaned_against_$B
  $PY $K/dense_clean.py $d seeds_$T/ct_$s.zarr $P/$B $P/${T}c_$s /workspace/views/${T}c_$s.jpg 0.45 > $O/logs/clean_${T}_$s.out 2>$O/logs/clean_${T}_$s.err \
    && { cat $O/logs/clean_${T}_$s.out >> $L; tail -1 $O/logs/clean_${T}_$s.out > $M; } || echo "clean $T $s FAILED" >> $L; }
export -f clean_one; export P B K PY O L
head -1 $O/clean_jobs.txt | while read -r T s d; do clean_one $T $s $d; done
tail -n +2 $O/clean_jobs.txt | xargs -r -P $CLEANP -L 1 bash -c 'clean_one "$0" "$1" "$2"'
$PY - "$TAGS" "$OT" >> $L 2>&1 <<'EOF'
import cv2, numpy as np, glob, os, sys
fs = sum((sorted(glob.glob(f'/workspace/views/{t}c_s*.jpg')) for t in sys.argv[1].split()), []); ims = []
for f in fs:
    a = cv2.resize(cv2.imread(f), (500, 500)); cv2.putText(a, os.path.basename(f)[:-4], (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2); ims.append(a)
while len(ims) % 5: ims.append(np.zeros((500, 500, 3), np.uint8))
if ims: cv2.imwrite(f'/workspace/views/post_{sys.argv[2]}_clean.jpg', np.vstack([np.hstack(ims[i:i + 5]) for i in range(0, len(ims), 5)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print('montage', len(fs))
EOF
echo "$(date +%T) CLEAN_DONE ($(grep -c '^{"piece' $L) cleaned, $(grep -c 'FAILED' $L) failed)" >> $L
LIST=$($PY - "$L" <<'EOF'
import json, sys
r = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"piece"')]
import os; mc, mn = float(os.environ.get('MINCON', 0.03)), float(os.environ.get('MINNEW', 0.15))
r = [x for x in r if x['contact_kept_cm2'] >= mc and x['new_kept_cm2'] >= mn]
print(' '.join(x['piece'] for x in sorted(r, key=lambda x: -x['new_kept_cm2'])))
EOF
)
echo "$(date +%T) merge list: $LIST" >> $L
CUR=$B; i=0; JOINS=""
[ -f /workspace/views/$B.jpg ] ||{ R $B $O/q_$B.zarr 0.3; $PY $K/gentle_view.py $O/q_$B.zarr /workspace/views/$B.jpg 4500 >> $L 2>&1; }
for pc in $LIST; do i=$((i + 1)); out=${OT}_j$i
  (cd /workspace/hx/pipeline && AFV_AXIS_ORDER=xyz OMP_NUM_THREADS=16 $PY flatten_join_seam.py $P/$CUR $P/$pc --name $out --afv /workspace/afv/PHerc1545_afv_v2.afv --glue-normal 7 --dens 1 --outer 2 --freeze-a 400 > $O/logs/join_$out.log 2>&1)
  if [ -f $P/$out/x.tif ]; then
    fl=$(grep -o 'flipped [0-9]*' $O/logs/join_$out.log | tail -1 | awk '{print $2}'); fl=${fl:-0}
    if [ "$fl" -gt "$FLIPMAX" ]; then mv "$P/${out:?}" "$O/rejected/$out"; echo "$(date +%T) REJECTED $pc (flipped $fl > $FLIPMAX)" >> $L; continue; fi
    echo "$(date +%T) MERGE $CUR + $pc -> $out: $(grep wrote $O/logs/join_$out.log | sed 's/.*grid/grid/') | flipped $fl" >> $L
    CUR=$out; JOINS="$JOINS $out"
  else echo "$(date +%T) MERGE + $pc FAILED: $(grep -v Warn $O/logs/join_$out.log | tail -1 | cut -c1-200)" >> $L; fi
done
# ONE render of the result; every piece's before/after comes from it (piece_views.py), no per-join renders
if [ "$CUR" != "$B" ]; then R $CUR $O/ct_$CUR.zarr 1; $PY $K/gentle_view.py $O/ct_$CUR.zarr /workspace/views/$CUR.jpg 4500 >> $L 2>&1
  $PY $K/piece_views.py $B $CUR $O/ct_$CUR.zarr $OT $JOINS >> $L 2>&1; fi
echo "$(date +%T) POST_DONE $CUR" >> $L
