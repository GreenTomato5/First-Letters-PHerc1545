#!/usr/bin/env bash
# ab_grow.sh SEEDS6 TAG STEP GEN 'EXTRA_JSON' : patched grower (seed_normal per seed, lines "x y z nx ny nz"), step 5 (normal_grids_s5)
# or 20 (normal_grids/L0), loss-weight overrides from EXTRA_JSON (e.g. {"straight_weight":0.05}). Then CT render + texture + report
# against SHEET (area, on-sheet contact, new, other wrap, texture). Output /workspace/seeds_TAG/, views/seeds_TAG.jpg. Threads: TH, NP.
C=$1; T=$2; STEP=$3; GEN=$4; EXTRA=${5:-"{}"}; O=/workspace/seeds_$T; mkdir -p $O/patches $O/logs; L=$O/log
B=/workspace/vc_seedn/src/build/ci-release-gcc/bin; BR=/workspace/ft/villa/volume-cartographer/build/ci-release-gcc/bin; PY=/workspace/ft/villa/vesuvius/.venv/bin/python
M7=/workspace/m7local.zarr; VOL=20250821151648-9.362um-1.2m-113keV-masked.zarr; SHEET=${SHEET:-/workspace/patches/n2_j4_masked}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=${TH:-2}
if [ "$STEP" = 5 ]; then NG=/workspace/normal_grids_s5; CR=/workspace/vc_cache_dense; else NG=/workspace/normal_grids/L0; CR=/workspace/vc_cache_m7; fi
n=0; : > $O/seeds.txt
while read -r x y z nx ny nz; do [ -z "$nz" ] && continue; n=$((n + 1)); s=$(printf "s%02d" $n); echo "$x $y $z $s" >> $O/seeds.txt
  $PY -c "import json;p=json.load(open('/workspace/egrow/params_sec.json'));p['snapshot-interval']=20;p.update(generations=$GEN,thread_limit=${TH:-2},min_area_cm=0.002,step_size=float($STEP),normal_grid_path='$NG',cache_root='$CR',seed_normal=[$nx,$ny,$nz]);p.update(json.loads('$EXTRA'));json.dump(p,open('$O/logs/$s.json','w'))"
done < $C
echo "$(date +%T) growing $n seeds, step $STEP, $GEN gens, overrides $EXTRA" >> $L
cat $O/seeds.txt | xargs -P ${NP:-4} -L 1 bash -c 'mkdir -p '"$O"'/patches/$3; timeout 4h '"$B"'/vc_grow_seg_from_seed '"$M7"' '"$O"'/patches/$3 '"$O"'/logs/$3.json $0 $1 $2 > '"$O"'/logs/$3.log 2>&1; echo "$(date +%T) $3 exit $?" >> '"$L"
for d in $O/patches/s*/*/; do [ -f $d/x.tif ] || continue; s=$(basename $(dirname $d))
  $BR/vc_render_tifxyz --volume /workspace/vcache/PHerc1545.zarr --remote-url s3://vesuvius-challenge-open-data/PHerc1545/volumes/$VOL/ --segmentation $d --zarr-output $O/ct_$s.zarr --scale 0.4 --group-idx 0 --num-slices 11 --cache-gb 16 --voxel-size 9.362 --voxel-unit micrometer > $O/logs/ct_$s.log 2>&1
  $PY /workspace/pkg/texture_score.py $O/ct_$s.zarr 2.5 $O/tex_$s.npy 3 7 >> $L 2>&1
done
$PY /workspace/pkg/seed_report.py $O $SHEET /workspace/views/seeds_$T.jpg >> $L 2>&1
echo "$(date +%T) SEEDS_DONE" >> $L
