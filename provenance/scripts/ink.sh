#!/usr/bin/env bash
# ink.sh GPU ZARR OUTDIR TAG CKPT w1 w2 ...   (thread-capped; skips existing; log OUTDIR/ink.log)
gpu=$1; Z=$2; O=$3; tag=$4; ck=$5; shift 5; cd /workspace/ft/villa/vesuvius; mkdir -p $O
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
for s in "$@"; do f=$O/${tag}_s$s.tif; [ -s $f ] && continue
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -m vesuvius.ink_detection.inference.infer $Z $ck $f --overlap 0.5 --blend-mode hann --batch-size 8 --num-workers 10 --direction reverse --layer-start $s --layer-end $((s + 17)) > $O/${tag}_s$s.log 2>&1
  [ -s $f ] && echo "$(date +%T) $tag s$s OK" >> $O/ink.log || echo "$(date +%T) $tag s$s FAILED" >> $O/ink.log; done
