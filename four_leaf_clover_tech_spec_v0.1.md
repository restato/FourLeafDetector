
# 🍀 Four-Leaf Clover Detection – Tech Specification (v0.1)

## 1. Overview
This document describes the technical specification for a Four-Leaf Clover detection system using YOLOv8.
The goal is to build a robust, real-world–ready detector that supports both functional accuracy and user experience (UX) modes such as Hint / Reveal.

---

## 2. Problem Definition

### 2.1 Task
- **Primary Task**: Object Detection
- **Target Object**: Four-leaf clover
- **Output**:
  - Presence score (image-level)
  - Bounding box(es) for detected four-leaf clover(s)

### 2.2 Constraints
- Small object size
- High background complexity (grass, shadows, overlapping leaves)
- Severe class imbalance (few positives, many negatives)
- Real-time or near-real-time inference requirement

---

## 3. Dataset Specification

### 3.1 Dataset Status
- Dataset is prepared with **train / validation / test** splits.
- Splits are assumed to be leakage-safe (same location/session not shared across splits).

### 3.2 Classes
```yaml
names:
  0: four_leaf_clover
```

> Note: Three-leaf clovers and similar plants are included as **background / negative samples**.

### 3.3 Annotation Format
- YOLO format:
```text
class_id x_center y_center width height
```
- Coordinates normalized to [0,1]
- Bounding box guideline:
  - Enclose only the four leaves
  - Exclude hand, excessive background
  - ~10–15% padding allowed

### 3.4 Image Characteristics
- Resolution: variable
- Orientation: unrestricted (rotation allowed)
- Capture conditions:
  - Handheld
  - Natural lighting
  - Motion blur / noise allowed

---

## 4. Model Specification

### 4.1 Architecture
- **Base Model**: YOLOv8
- **Variant**:
  - MVP: YOLOv8n or YOLOv8s (Detection)
  - v1+: YOLOv8-seg (optional)

### 4.2 Rationale
- Anchor-free, strong small-object performance
- Fast training & inference
- Unified detection / segmentation framework
- Proven real-world and research usage

---

## 5. Training Configuration (Recommended)

### 5.1 Input
- Image size: 640 or 768
- Tiling: enabled for high-resolution images

### 5.2 Augmentation
- Color jitter (HSV)
- Random brightness / contrast
- Rotation (±15°)
- Blur / noise
- Cutout (light)

### 5.3 Optimization
- Optimizer: AdamW (default YOLOv8)
- Epochs: 100 (early stopping enabled)
- Batch size: hardware-dependent
- Loss:
  - Box: CIoU
  - Classification: BCE / focal-style

---

## 6. Evaluation Metrics

### 6.1 Offline Metrics
- mAP@0.5
- mAP@[0.5:0.95]
- Recall @ fixed FP threshold
- Precision on full (negative-heavy) test set

### 6.2 Error Analysis
- False positives on:
  - Three-leaf clovers
  - Overlapping leaves
  - Shadows / highlights
- Missed detections on:
  - Very small objects
  - Partial occlusion

---

## 7. Inference & Serving

### 7.1 Inference Modes (UX-aware)
- **Hint Mode**
  - High recall threshold
  - Soft visual cue (heat / region highlight)
- **Reveal Mode**
  - High precision threshold
  - Bounding box overlay

### 7.2 Thresholds
- Thresholds are configurable per mode
- User-adjustable sensitivity supported

### 7.3 Deployment Targets
- Server inference (MVP)
- On-device inference (v1+ optional)
- Export formats:
  - ONNX
  - TensorRT / CoreML (future)

---

## 8. Iteration Plan

### MVP
- Single-class detection
- Bounding box only
- Server-based inference

### v1
- Hard negative mining loop
- Improved UX thresholds
- Optional segmentation

### v2
- Leaf-count verification
- User feedback–driven retraining
- On-device optimization

---

## 9. Risks & Mitigations

| Risk | Mitigation |
|----|----|
| Overfitting to green background | Strong negatives + augmentation |
| High false positives | Threshold tuning + hard negatives |
| Loss of user agency | Hint-first UX design |

---

## 10. Summary

This Tech Spec defines a practical, extensible baseline for Four-Leaf Clover detection.
The system prioritizes real-world robustness, user experience, and iterative improvement over benchmark-only optimization.

🍀
