# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Four-Leaf Clover Detection system using YOLOv8 (Ultralytics). This is a Python ML project that trains object detection models to identify four-leaf clovers, with the goal of exporting to CoreML for iOS deployment.

## Common Commands

### Environment Setup
```bash
source venv/bin/activate  # Activate Python virtual environment
```

### Training
```bash
# Local training on Apple Silicon (MPS)
python train.py

# Google Colab training (GPU)
# Upload clover_dataset.zip and use colab_training.ipynb or colab_training_fixed.ipynb
```

### Monitor Training Progress
```bash
./monitor.sh
```

### Evaluate and Export to CoreML
```bash
# Evaluate all trained models and export best to CoreML
python evaluate_and_export.py

# Export specific model
python export_model.py
```

### Convert CreateML Annotations to YOLO Format
```bash
python convert_to_yolo.py
```

## Dataset Structure

```
data/
├── train/
│   ├── images/           # Training images
│   ├── labels/           # YOLO format txt files
│   └── _annotations.createml.json
├── valid/
│   ├── images/           # Validation images
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

- Single class: `four_leaf_clover` (class_id: 0)
- YOLO annotation format: `class_id x_center y_center width height` (normalized 0-1)
- Train: ~1062 images, Valid: ~131 images

## Training Output

Trained models are saved to `runs/`:
- `runs/yolov8n_clover*/` - YOLOv8 Nano models
- `runs/yolov8s_clover*/` - YOLOv8 Small models

Each run contains:
- `weights/best.pt` - Best checkpoint
- `weights/last.pt` - Latest checkpoint
- `results.csv` - Training metrics

## Model Export

CoreML export creates `.mlpackage` files for iOS:
```python
model.export(format="coreml", imgsz=640, nms=True)
```

## Key Configuration

`dataset.yaml` defines dataset paths and class names. For Colab, update `path` to `/content`:
```yaml
path: /content
train: data/train/images
val: data/valid/images
```

## Device Selection

- Apple Silicon: `device="mps"`
- NVIDIA GPU: `device=0` or `device="cuda"`
- CPU: `device="cpu"`
