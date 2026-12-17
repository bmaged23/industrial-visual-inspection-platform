# TSFabrics data QA (M1.1)

Checked on 17 December 2026: first remotely, then on the full archive on a Kaggle CPU kernel
(`vi-data`, commit 2f6d830). The archive MD5 matches (`0ec5124111b17234b41f529983eb4e98`) and all
100,447 PNGs (93,196 frames, 3,946 cutline masks, 3,305 defect masks) decode at 800 x 640
(`pixel_check.json`; some masks are stored as 3- or 4-channel PNGs and are read as grayscale).
Inventory and split reproduce exactly from the local archive.

## Confirmed

- Figshare version 1, CC BY 4.0, one zip of 9,187,191,764 bytes.
- 93,196 frames in 22 sequences, numbered without gaps. No byte-identical images.
- 3,296 frames carry a defect label (3 to 9), matching the paper. 3,946 are cutline frames.
- Every defect mask is 800 x 640 and non-empty after thresholding at 128.

## Resolution (approved by Bola, 17 December 2026)

Cleaning rule in `src/visioninspect/data/cleaning.py`, decided from train/val QA before any model
result and applied identically to every split:

1. Defect masks with a full-height strip plus another region lose the strip (54 masks: train 41
   missed_stitch + 11 hole, test 2 missed_stitch, none in validation). Strip-only masks
   (dropped_stitch) are kept.
2. The 10 normal-labelled frames of `T1_S164_I192_1` (258 to 267, validation) with a strip-only
   mask become normal. Validation therefore has 173 defect frames in 26 runs.

The rule runs after split allocation; the split itself is unchanged. `random_frames_by_class.jpg`
shows random train/val frames per class with masks (red defect, blue cutline).

## Problems found (kept for the record)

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
