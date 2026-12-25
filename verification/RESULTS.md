# Re-run results

## GPU re-run (2026-12-25)

- GPU: NVIDIA GeForce RTX 4090, driver 595.99.02.
- Environment: villa @ d63d3e96 (`git archive` of vesuvius, segmentation/models/batchgeneratorsv2, segmentation/models/arch/nnunet,
  volume-cartographer), `uv sync --frozen --python 3.14.8 --extra models --no-install-package volume-cartographer` from the committed
  uv.lock: torch 2.12.1+cu130, nvidia-cudnn-cu13 9.20.0.48, numpy 2.4.6, monai 1.6.0, timm 1.0.27. These are the versions in the original
  submission run's setup log; that run used CPython 3.14.10, here 3.14.8 (the Dockerfile pins 3.14.8 with uv 0.13.0, exactly as in this re-run; uv 0.13.0 has no 3.14.10 build).
- Command: `reproduce.py --out work --render render36.zarr --villa villa/vesuvius --python villa/vesuvius/.venv/bin/python --device cuda --verify`
  with the render from the CPU check below (its CT images are byte-identical to the submitted ones, see below). Log: `gpu_rerun_run.log`.

| Output | vs submitted |
|---|---|
| `PHerc1545_text_surface_02.png` (submission image) | max diff 6/255, 0.359 % of pixels differ |
| `supplemental/01_ink_mean_v3_studio_1cm.png` | max diff 4/255, 0.660 % |
| `supplemental/02_reader-v3_mean_w6-9_1cm.png` | max diff 6/255, 0.567 % |
| `supplemental/02b_studio_mean_t24-26_1cm.png` | max diff 6/255, 0.846 % |
| `supplemental/04_CT_max8-18_1cm.png` | identical |
| `supplemental/04b_CT_mean6-22_1cm.png` | identical |
| `supplemental/ink_mean_v3_studio.tif` (ink map) | max diff 4/255, 0.660 % |

- Determinism on one GPU: reader-v3 window 6 run twice on the same 4090 → identical (0 differing pixels). The remaining differences come
  from running on a different GPU model than the original submission run (not recorded in the saved logs).

## CPU checks

| Check | Result |
|---|---|
| render36 of the submitted mesh, streamed from S3 → both CT images | identical to the submitted files |
| reader-v3 w6–9 on CPU → `02_reader-v3_mean_w6-9_1cm.png` | max diff 6/255, 1.129 % of pixels |
| `apply_mask.py` final hand mask on `provenance/intermediates/q3m_j25_masked_r6f_gf` | submitted mesh x/y/z identical |
| `apply_mask.py` first hand mask on `provenance/intermediates/q3m_j25` | `q3m_j25_masked` identical |

## Docker

`docker/Dockerfile` reproduces the GPU re-run environment above (same commit, same lockfile, Python 3.14.8 with uv 0.13.0, villa's own
volume-cartographer build preset; `libvolcomp.so`, which villa's install step leaves out at this commit, is copied into place).

Built and run (2026-12-25, podman, CPU only, so the inference outputs of the GPU re-run were placed in `/work` and their steps skipped):
- the image renders the submitted mesh from the public S3 scan with its own `vc_render_tifxyz`;
- `04_CT_max8-18_1cm.png` and `04b_CT_mean6-22_1cm.png` from that render: identical to the submitted files;
- model checksums pass (reader-v3 and Studio downloaded with Docker's own SHA-256 checks);
- build + verify inside the container: same numbers as the GPU re-run (submission image max diff 6/255 on 0.359 % of pixels).
