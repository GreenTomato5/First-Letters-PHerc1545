# Mesh provenance: PHerc1545_text_surface_02

The submitted mesh `submission/mesh/PHerc1545_text_surface_02/` is byte-identical (x/y/z.tif) to the working segment
`q3m_j25_masked_r6f_gf_masked`. Its chain, last steps first:

| Step | Output segment | Made by | Kept here | Re-run check |
|---|---|---|---|---|
| final hand mask | `q3m_j25_masked_r6f_gf_masked` (= submitted mesh) | `scripts/apply_mask.py` + `cut_mask.png` (mask painter) | `../submission/mesh/` | **byte-identical** from `intermediates/q3m_j25_masked_r6f_gf` + the submitted `cut_mask.png` |
| infill (tracer, resume mode) | `q3m_j25_masked_r6f_gf` | `scripts/grow_infill.py` (params in its `infill_report.json`: max_hole 4000, close 9, 874 holes, 2.35 cm² filled) | `intermediates/q3m_j25_masked_r6f_gf/` | not re-run (needs `q3m_j25_masked_r6f` and the VC tracer) |
| whole-sheet re-flatten | `q3m_j25_masked_r6f` | `scripts/reflatten.py` (log: grid 894×800, 23.8 cm², 342 s) | **not preserved** | — |
| recto fit ±6 vox | `q3m_j25_masked_r6` | `scripts/full_recto.sh` → `v2_infer.py`, `v2_recto.py`, `dense_lock.py` (args `3 4 6`) | **not preserved** | — |
| first hand mask | `q3m_j25_masked` | `scripts/apply_mask.py` + its `cut_mask.png` | `intermediates/q3m_j25_masked/` | **byte-identical** from `intermediates/q3m_j25` + its `cut_mask.png` |
| growth + seam joins (25 join rounds) | `q3m_j25` (26.07 cm²) | `vc_grow_seg_from_seed` patched by `scripts/patch_seedplane.py`; seeds `overnight_seeds.py`, `seed_normals.py`; cleaning `dense_clean.py`, `texture_score.py`; joins `flatten_join_seam.py`, `post3.sh`; checks `seam_skip_check.py`, `piece_views.py`; per-piece approval by hand | `intermediates/q3m_j25/` | not re-run (manual approvals) |

Logs from the original GPU run (`logs/`): `refine_q3m_j25_masked.log` (recto + re-flatten), `final_ink.log`, `studio.log` (Studio t22–t32 runs on
this mesh, incl. the submitted t24 and t26), `studio_ckpt_sha.txt` (SHA-256 of the Studio checkpoint as downloaded).

Helper scripts referenced by `full_recto.sh`, `studio_run.sh`, `ink.sh` that only write preview images or viewer exports
(mesh_export.py, win_view.py) are not included; they do not affect any output.

## Re-run checks (2026-12-25, CPU)

- `apply_mask.py intermediates/q3m_j25_masked_r6f_gf ../submission/mesh/PHerc1545_text_surface_02/cut_mask.png OUT` → x/y/z identical to the submitted mesh.
- `apply_mask.py intermediates/q3m_j25 intermediates/q3m_j25_masked/cut_mask.png OUT` → x/y/z identical to `intermediates/q3m_j25_masked`.
