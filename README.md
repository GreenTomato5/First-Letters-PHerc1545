# PHerc1545: First Letters

![The submitted PHerc1545 surface rendered as papyrus, ink in black](images/papyrus_render_small.jpg)

*Winning entry to the [Vesuvius Challenge](https://scrollprize.org) First Letters Prize for PHerc1545. Derived from the [submission image](submission/PHerc1545_text_surface_02.png) for viewing*

## Ink predictions

Ink detection used two released models without finetuning
- [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt) soft-loss release `studio-softloss-20261023` (EMA weights), two depth placements;
- [reader-v3](https://huggingface.co/domenicor046/reader-v3), original weights, windows 6–9.

Each model's maps are normalised and averaged, then the two models are averaged.

## Reading

A later refinement of the same sheet brought out a full line, read by Nicola Bodill as

```
] πάθη ψυχῆϲ̣ ..ρ[
```

**πάθη ψυχῆϲ**: "the affections / passions / sufferings of the soul", a phrase found in Polystratus and Philodemus among the Herculaneum papyri.

![The line πάθη ψυχῆϲ on the later surface](images/reading_line_papyrus.png)

*Ink on the later surface (Studio + reader-v3), 1 px = 9.362 µm. Details and parallels in [`reading/`](reading/).*

## Contents

| Path | |
|---|---|
| `submission/` | the submission as shipped: image, mesh (tifxyz), supplemental images, original README |
| `images/` | the renders in this README |
| `reading/` | later surface, ink and CT crops, reading and parallels |
| `reproduce/` | `reproduce.py` (mesh → render → ink → images → check), `build_submission.py` (image recipe), models + checksums, Studio inference code |
| `docker/` | the reproduction image |
| `provenance/` | how the mesh was made: scripts, saved mesh stages, logs ([`MESH_PROVENANCE.md`](provenance/MESH_PROVENANCE.md)) |
| `verification/` | re-run results ([`RESULTS.md`](verification/RESULTS.md)) |

## Reproduce

```
docker build -f docker/Dockerfile -t pherc1545 .
docker run --gpus all -v $PWD/work:/work -v $PWD/cache:/cache pherc1545
```

This renders the mesh from the public scan, runs both models, rebuilds the submission images in `work/images/` and compares them with
`submission/`.

## Team

Otto Watson-Brown, Nicola Bodill, Liam Warner

## License

MIT, see [`LICENSE`](LICENSE).
