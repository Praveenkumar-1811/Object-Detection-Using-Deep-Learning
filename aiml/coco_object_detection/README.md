# Object Detection using Deep Learning (CNN) — COCO Dataset

A complete, academic-grade object detection system using **Faster R-CNN** with a **ResNet-50 + Feature Pyramid Network (FPN)** backbone, trained and evaluated on the **COCO 2017** dataset.

> **Course**: AI/ML Project  
> **Architecture**: Faster R-CNN (Region-based Convolutional Neural Network)  
> **Framework**: PyTorch + TorchVision  
> **Dataset**: COCO 2017 (80 object categories)

---

## Project Structure

```
coco_object_detection/
├── models/
│   ├── __init__.py          # Package initializer
│   └── model.py             # Faster R-CNN model definition
├── utils/
│   ├── __init__.py          # Package initializer
│   ├── dataset.py           # Custom COCO Dataset & DataLoader
│   └── labels.py            # 91 COCO category names
├── dataset/                 # COCO 2017 images & annotations (download separately)
│   ├── train2017/
│   ├── val2017/
│   └── annotations/
├── train.py                 # Training pipeline with checkpointing
├── detect.py                # Inference: image / video / webcam detection
├── evaluate.py              # COCO mAP evaluation on validation set
├── visualize.py             # Generate sample detection output images
├── download_dataset.py      # Automated COCO 2017 dataset downloader
├── requirements.txt         # Python dependencies
├── README.md                # This file
└── Documentation.md         # Detailed academic report
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Real-time Webcam Detection (no dataset needed)
```bash
python detect.py --webcam
```

### 3. Detect Objects in an Image or Video
```bash
python detect.py --image path/to/photo.jpg --output result.jpg
python detect.py --video path/to/clip.mp4 --output result.mp4
```

### 4. Generate Sample Output Images
```bash
python visualize.py
```

---

## Training (requires COCO dataset)

### Step 1: Download COCO 2017
```bash
python download_dataset.py             # Full dataset (~19 GB)
python download_dataset.py --val_only  # Validation only (~1.2 GB)
```

### Step 2: Train the Model
```bash
python train.py --epochs 5 --batch_size 2
```

### Step 3: Evaluate on Validation Set
```bash
python evaluate.py
python evaluate.py --weights ./checkpoints/best_model.pth
```

---

## Key Features

| Feature | Description |
|---------|-------------|
| **Pre-trained Model** | Uses COCO-pretrained Faster R-CNN — works out of the box |
| **80 Object Classes** | Detects people, vehicles, animals, furniture, food, electronics, etc. |
| **Real-time Detection** | Live webcam inference with bounding boxes and confidence scores |
| **mAP Evaluation** | Official COCO metrics (AP@50, AP@75, AP for small/medium/large objects) |
| **GPU Acceleration** | Automatic CUDA support with CPU fallback |
| **Checkpointing** | Saves best model + per-epoch checkpoints during training |

---

For a detailed academic report on the methodology, architecture, and evaluation, see [Documentation.md](./Documentation.md).
