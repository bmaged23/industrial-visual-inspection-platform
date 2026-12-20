---
license: cc-by-4.0
library_name: onnx
pipeline_tag: object-detection
tags:
  - defect-detection
  - visual-inspection
  - textile
  - yolov8
  - unet
  - onnx
datasets:
  - TSFabrics
---

# VisionInspect: fabric defect detection (YOLOv8n + U-Net, ONNX)

Two models that work as one inspection pipeline for continuous textile footage (800 x 640
grayscale, 30 fps):

1. **YOLOv8n** screens every frame and draws boxes around defects (one class, "defect").
2. **U-Net** runs only on frames YOLOv8n flags and outlines the defect at pixel level, with an
   area-based severity (low / medium / critical).
3. An **event tracker** turns per-frame detections into alarms: an alarm fires after 3
   detections within 10 frames (links up to 200 px apart, ends after 10 frames without one).

All settings are in `deploy.yaml` and were chosen on the validation split only.
Source code, training and evaluation: https://github.com/bmaged23/industrial-visual-inspection-platform

## Files

| File | What it is |
|---|---|
| `yolov8n.onnx` | YOLOv8n detector, static input 1 x 3 x 512 x 640 (rectangular letterbox of 800 x 640) |
| `unet.onnx` | U-Net (ResNet-34 encoder, ImageNet-pretrained), input 1 x 3 x 512 x 640, defect probability map |
| `deploy.yaml` | Frozen thresholds and tracker setting |
| `reports/` | The evaluation reports the numbers below come from |

ONNX matches PyTorch: YOLO score difference < 1e-6 with identical boxes, U-Net map difference 3e-6.

## Training data

[TSFabrics](https://doi.org/10.6084/m9.figshare.29573381) (Ni et al., 2026, CC BY 4.0): 93,196
frames from 22 sequences (19 recording conditions: texture, speed, lighting) of moving fabric,
with defect masks for 7 defect types. Labels were cleaned with a documented rule (masks that add a
full-height strip to another region keep only the region).

The split is by recording condition (all takes of one texture/speed/lighting setting stay in
one split) so that near-identical frames never leak between train and test: train 6 groups,
validation 8 groups (13,412 frames), test 5 groups (6 sequences, 13,399 frames), seed 42.

Recipe (Kaggle T4, seed 42):

| | YOLOv8n | U-Net |
|---|---|---|
| Init | Ultralytics COCO-pretrained | ImageNet-pretrained ResNet-34 encoder |
| Training frames | 12,000 (all defect frames + seeded background subset) | 12,000 (same rule) |
| Epochs | 30 (patience 8), 640 px | 25 max (patience 6), best of 9, 640 x 512 |
| Selection | box mAP50 on validation | pixel AUPRO@5% on validation |

## Results

Frame-level ranking metrics (threshold-free), validation and the sealed test split:

| Model | Val AUROC | Val AP | Test AUROC [95% CI over sequences] | Test AP | Test AUPRO@5% | Worst corruption, test AUROC |
|---|---|---|---|---|---|---|
| YOLOv8n | 0.910 | 0.776 | 0.998 [0.996, 0.999] | 0.937 | n/a | 0.956 (motion blur) |
| U-Net | 0.811 | 0.572 | 0.990 [0.986, 0.996] | 0.951 | 0.960 | 0.740 (motion blur) |

YOLOv8n box mAP50 on validation: 0.617.

The deployed pipeline (alarm level), replayed frame by frame in order:

| Split | Defect events caught | False alarms | Flagged frames |
|---|---|---|---|
| Validation (setting chosen here) | 18 of 26 (69%) | 3 (about 24 per hour) | 89 of 13,412 |
| Test (setting frozen, run once) | 12 of 20 (60%) | 5 (about 40 per hour) | 265 of 13,399 |

Speed (ONNX Runtime, per frame, YOLO on every frame, U-Net on flagged frames only):

| Hardware | YOLOv8n p50 | U-Net p50 |
|---|---|---|
| Kaggle 4-core CPU | 102 ms (about 9.5 fps) | 603 ms |
| Laptop CPU (same machine) | 46.9 ms | 254 ms |
| GTX 1660 Ti laptop GPU (CUDA 12, onnxruntime-gpu 1.22) | 7.0 ms (about 130 fps) | 25.3 ms |

A 10-minute soak through the API on that GPU at 30 fps: 18,001 requests, 0 errors, model
time 15.6 ms on average, request p95 41 to 54 ms including HTTP and PNG decode.

## Limits (please read)

- **Dropped stitches on test.** Test caught 12 of 13 holes but 0 of 7 dropped-stitch events
  (all in one sequence, T1_S478_I118_2). Their best YOLO scores were 0.42 to 0.52, below the
  0.60 threshold frozen on validation. The threshold was not changed after seeing test.
- **Rare defect types are missed.** On validation, every hole (10 of 10) and most dropped
  stitches (8 of 10) are caught, but none of the color deviation (0 of 4), oil stain (0 of 1)
  or distortion (0 of 1) events. The whole dataset has only 10 to 28 frames of each of these
  types; this is a data limit, not a threshold choice (a lower threshold still catches at most
  20 of 26 on validation, with many more false alarms).
- **The split under-represents some lighting.** Dark recordings (grey level 35 to 52) are only
  in validation and test, never in training.
- **The test split is small** (6 sequences, mostly holes and dropped stitches), so test scores
  swing with one or two sequences (frame-level AUROC is high, event recall is 60%).
- **Single camera, single dataset.** Expect to re-tune thresholds and retrain on a new line,
  camera or fabric.
- The single "defect" class does not name the defect type.

## Intended use

Research and demonstration of a frame-screening + localization + event pipeline for textile
inspection. Not validated for production quality control without retraining and re-validation
on the target line.

## Citation

Dataset: Ni et al. (2026), TSFabrics, figshare, doi:10.6084/m9.figshare.29573381, CC BY 4.0.
