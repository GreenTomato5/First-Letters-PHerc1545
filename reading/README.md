# Fragment reading

![The later surface of the same sheet, ink in black over papyrus](../images/later_surface_papyrus_small.jpg)

*The later, refined surface of the same PHerc1545 sheet (`PHerc1545_text_surface_06.png`), ink in black over papyrus.
Full resolution: [`../images/later_surface_papyrus.jpg`](../images/later_surface_papyrus.jpg). It is not part of submission 2 itself.*

Reading of the central lines, by Nicola Bodill (as in the later submission):

```
] π̣ [
] [
] πάθη ψυχῆϲ̣ ..ρ[
]π̣ρ̣οc. . υ̣[
]υ̣[
]ν̣[
]τ̣ι̣ν π̣.[ ] α̣[
]ν[
5. ]τ̣ι̣ν π̣.[  or  ]η̣ν τ̣.[
```

**πάθη ψυχῆϲ** means "affections / passions / sufferings of the soul".

Some parallels in the Herculaneum papyri:
- Polystratus, *De contemptu*: P.Herc. 1150 col. 6 inf. 24, ψυχῆς πά̣θη
- Philodemus, *De poematis*: P.Herc. 1074 col. 99 14, [ἢ πάθη τ]ῆς ψυ[χῆς]
- Philodemus, *De electionibus et fugis*: P.Herc. 1251 col. 3 7–8, τὰ πάθη τῆς ψυχῆς

It is a common phrase, with many other parallels in philosophical, moral and even medical literature, e.g.:
- Aristotle, *De anima* 403a3. The work discusses the concept fully, with many parallels.
- Plutarch, *De vitioso pudore* 528c
- Sentences of Sextus 75b
- Galen, QAM 769K

## Files

| File | What |
|---|---|
| `PHerc1545_text_surface_06.png` | the later surface: ink black on white (left) and yellow over CT (right), 1 cm bar |
| `line_ink.tif` | ink map of the line ] πάθη ψυχῆϲ̣ ..ρ[ (float 0–1, 4100 × 850 px, 1 px = 9.362 µm) |
| `line_ct.tif` | CT under that line (max of render layers 8–18) |
| `../images/later_surface_papyrus*.jpg`, `../images/reading_line_*.png` | the images in this and the top-level README |

Ink on the later surface: F = clip(n(Studio t26) + n(reader-v3 w10), 0, 1) ^ 0.8, with n(p) = clip((p − c) / (1 − c), 0, 1) and c the 70th
percentile of each map over the mesh.
