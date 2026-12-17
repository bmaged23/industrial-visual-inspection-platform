# TSFabrics data QA (M1.1)

Checked on 17 December 2026 by reading the Figshare archive remotely. All 3,305 defect masks were
decoded. Images and cutline masks have **not** been decoded, and the archive MD5 has not been
verified, because the full 9.2 GB file has not been downloaded.

## Confirmed

- Figshare version 1, CC BY 4.0, one zip of 9,187,191,764 bytes.
- 93,196 frames in 22 sequences, numbered without gaps. No byte-identical images.
- 3,296 frames carry a defect label (3 to 9), matching the paper. 3,946 are cutline frames.
- Every defect mask is 800 x 640 and non-empty after thresholding at 128.

## Problems to resolve before the split is frozen

1. **Cutlines inside defect masks.** 54 defect masks combine a full-height strip with a separate
   region: 43 of the 44 `missed_stitch` masks and 11 `hole` masks. 38 of the 54 lie within 5 frames
   of a labelled cutline (86 of 2,703 strip-free defect masks in the same sequences do), and many
   others recur at the rotation period. These strips are very likely normal cutlines. Training on
   them would teach models to flag cutlines. Needs a visual review before any mask is changed.
2. **Label and mask disagree on 11 frames.** `T1_S164_I192_1` frames 258 to 267 have a defect mask
   but a normal label. `T2_S287_I185_1` frame 372 has an oil-stain label but no mask. All are
   treated as defects for now and flagged with `label_conflict`.
3. **Grey values in 153 masks.** Binarized at 128.
4. **Defects are concentrated.** Only 10 of 22 sequences have any, and `T1_S555_I117_1` holds 1,762
   of the 3,305 masks. Validation and test therefore rest on very few independent sequences, so
   confidence intervals will be wide.
5. **The author README disagrees with the published files.** It lists a sequence (`T1_S102_I74_1`)
   that is not in the archive, and 21 defect frames for `T1_S555_I117_1` instead of 1,762. The
   archive is used as the source of truth.

Files: `inventory.json`, `mask_audit.json`, `split.md`.
