# Fragment reading: πάθη ψυχῆϲ

This line comes from a later, refined surface of the same PHerc1545 sheet (`PHerc1545_text_surface_06.png`). It is not part of
submission 2 itself.

```
] πάθη ψυχῆϲ̣ ..ρ[
```

**πάθη ψυχῆϲ**: "affections / passions / sufferings of the soul" (reading by our papyrologist).

Parallels in the Herculaneum papyri:
- Polystratus, *De contemptu*: P.Herc. 1150 col. 6 inf. 24, ψυχῆς πά̣θη
- Philodemus, *De poematis*: P.Herc. 1074 col. 99 14, [ἢ πάθη τ]ῆς ψυ[χῆς]
- Philodemus, *De electionibus et fugis*: P.Herc. 1251 col. 3 7–8, τὰ πάθη τῆς ψυχῆς

The phrase is common in philosophical, moral and medical writing, e.g. Aristotle, *De anima* 403a3; Plutarch, *De vitioso pudore*
528c; Sentences of Sextus 75b; Galen, QAM 769K.

## Files

| File | What |
|---|---|
| `PHerc1545_text_surface_06.png` | the later surface: ink black on white (left) and yellow over CT (right), 1 cm bar |
| `line_ink.tif` | ink map of the line (float 0–1, 4100 × 850 px, 1 px = 9.362 µm) |
| `line_ct.tif` | CT under the line (max of render layers 8–18) |
| `../images/reading_line_papyrus.png`, `../images/reading_line_ink.png` | the line as shown in the top-level README |

Ink on that surface: F = clip(n(Studio t26) + n(reader-v3 w10), 0, 1) ^ 0.8, with n(p) = clip((p − c) / (1 − c), 0, 1) and c the 70th
percentile of each map over the mesh.
