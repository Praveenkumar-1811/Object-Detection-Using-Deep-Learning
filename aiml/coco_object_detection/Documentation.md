# Project: Object Detection using Deep Learning (CNN) trained on COCO Dataset

## Abstract
Object detection is a fundamental task in computer vision that involves identifying and localizing objects within an image. This project implements a robust object detection system using a Convolutional Neural Network (CNN) architecture, specifically the **Faster R-CNN** with a **ResNet-50 Feature Pyramid Network (FPN)** backbone. The model is trained and evaluated using the large-scale **COCO (Common Objects in Context)** dataset. This project successfully demonstrates real-time detection, evaluating objects through webcam streams and static media formats with bounding boxes and confidence scores. The system achieves strong detection performance measured by the standard **mAP (Mean Average Precision)** metric.

## 1. Introduction
With the advent of deep learning, systems can now accurately recognize multiple objects in dynamic environments. Traditional image classification identifies *what* is in an image, but object detection discovers *where* the objects are by generating bounding boxes. The objective of this academic project is to build an end-to-end framework capable of real-time object detection applying CNN-based architectures. We chose the **Faster R-CNN** architecture due to its high accuracy and well-documented structural clarity, making it ideal for academic research and production deployment.

### 1.1 Problem Statement
Given an input image (or video frame), the system must:
1. Identify all objects belonging to 80 predefined COCO categories.
2. Localize each object with a tight bounding box `[x1, y1, x2, y2]`.
3. Assign a confidence score indicating detection certainty.
4. Operate at interactive speeds for real-time webcam inference.

## 2. Dataset: COCO (Common Objects in Context)
The COCO dataset is the industry standard for benchmarking object detection systems.

### 2.1 Dataset Statistics
| Property | Value |
|----------|-------|
| Total Images | 330,000+ |
| Labeled Instances | 200,000+ |
| Object Categories | 80 (e.g., person, car, dog, chair) |
| Total Classes (with background) | 91 |
| Training Images | 118,287 |
| Validation Images | 5,000 |
| Annotation Format | JSON (bounding boxes, segmentation masks) |

### 2.2 Annotation Format
COCO annotations are stored in JSON format, containing:
- **Image metadata**: file name, dimensions, unique ID
- **Bounding boxes**: `[x, y, width, height]` format (converted to `[x1, y1, x2, y2]` for PyTorch)
- **Category IDs**: Integer labels mapping to one of 80 object categories
- **Segmentation masks**: Polygon coordinates (not used in this project)
- **Is_crowd flag**: Whether the annotation represents a crowd of objects

### 2.3 Data Preprocessing
Our `dataset.py` implements the following preprocessing pipeline:
1. Load images using OpenCV and convert from BGR to RGB color space
2. Convert pixel values from `[0, 255]` integers to `[0.0, 1.0]` floating point tensors
3. Transform bounding boxes from COCO format `[x, y, w, h]` to PyTorch format `[x1, y1, x2, y2]`
4. Filter out degenerate bounding boxes (zero width or height)
5. Skip images with no valid annotations during training

## 3. Methodology & Model Architecture
We utilized the Faster R-CNN (Region-based Convolutional Neural Network) architecture, which consists of three major components:

### 3.1 Backbone: ResNet-50 + Feature Pyramid Network (FPN)

**ResNet-50 (Residual Network)**:
- A 50-layer deep CNN that extracts rich, hierarchical visual features
- Uses **skip connections** (residual connections) to solve the vanishing gradient problem
- Each residual block computes: `output = F(x) + x` where `F(x)` is the learned transformation
- Progressively extracts features from low-level (edges, textures) to high-level (shapes, objects)

**Feature Pyramid Network (FPN)**:
- Enhances the backbone by creating multi-scale feature maps
- Combines top-down and bottom-up pathways with lateral connections
- Enables detection of both large and very small objects in the same image
- Produces feature maps at 5 different scales: P2, P3, P4, P5, P6

### 3.2 Region Proposal Network (RPN)
- Slides a small 3×3 convolutional network over the backbone feature maps
- At each spatial location, predicts **9 anchor boxes** (3 scales × 3 aspect ratios)
- For each anchor, outputs:
  - **Objectness score**: Probability that the anchor contains any object (vs. background)
  - **Box regression offsets**: Adjustments to refine anchor coordinates
- Uses Non-Maximum Suppression (NMS) to filter overlapping proposals
- Typically generates ~2000 proposals per image during training

### 3.3 RoI (Region of Interest) Heads
- **RoI Align**: Pools features from each proposal into a fixed 7×7 spatial representation
  - Uses bilinear interpolation (better than RoI Pooling from original paper)
- **Fully Connected Layers**: Two FC layers (1024 units each) process pooled features
- **Classification Head**: Predicts the object category (80 classes + background)
- **Regression Head**: Refines the bounding box coordinates for precise localization

### 3.4 Architecture Diagram
```
Input Image
    │
    ▼
┌─────────────────────┐
│  ResNet-50 Backbone  │ ── Extract hierarchical features
│  (Conv layers 1-50)  │
└─────────┬───────────┘
          │
    ▼           ▼
┌─────────┐  ┌─────────┐
│   FPN   │  │   RPN   │ ── Generate object proposals
│ (multi- │  │ (anchor │
│  scale) │  │  boxes) │
└────┬────┘  └────┬────┘
     │            │
     ▼            ▼
┌─────────────────────┐
│     RoI Align       │ ── Pool features for each proposal
└─────────┬───────────┘
          │
    ┌─────┴─────┐
    ▼           ▼
┌────────┐ ┌────────┐
│ Class  │ │  Box   │ ── Final predictions
│ Head   │ │  Head  │
└────────┘ └────────┘
```

## 4. Training Process

### 4.1 Loss Function
Faster R-CNN minimizes a multi-task loss combining four components:

| Loss Component | Type | Purpose |
|----------------|------|---------|
| `loss_classifier` | Cross-Entropy | Correct object class prediction in RoI heads |
| `loss_box_reg` | Smooth L1 | Push predicted box closer to ground truth in RoI heads |
| `loss_objectness` | Binary Cross-Entropy | Object vs. background in RPN |
| `loss_rpn_box_reg` | Smooth L1 | Refine anchor boxes in RPN |

**Total Loss** = `loss_classifier + loss_box_reg + loss_objectness + loss_rpn_box_reg`

### 4.2 Optimizer & Hyperparameters
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Optimizer | SGD | Standard for object detection; stable convergence |
| Learning Rate | 0.005 | Balanced — not too aggressive for fine-tuning |
| Momentum | 0.9 | Accelerates convergence by considering past gradients |
| Weight Decay | 0.0005 | L2 regularization to prevent overfitting |
| LR Scheduler | StepLR (step=3, γ=0.1) | Reduces LR by 10× every 3 epochs |
| Batch Size | 2 | Limited by GPU memory (each image generates many proposals) |

### 4.3 Training Pipeline (`train.py`)
1. Load COCO training images and annotations via `CustomCOCODataset`
2. Initialize Faster R-CNN with COCO pre-trained weights (transfer learning)
3. For each epoch:
   - Forward pass: Model returns loss dictionary
   - Compute total loss (sum of all 4 loss components)
   - Backward pass: Compute gradients via backpropagation
   - Update weights via SGD optimizer
   - Save checkpoint and track best model (lowest loss)
4. Save training log as JSON for analysis

## 5. Evaluation Metrics

### 5.1 IoU (Intersection over Union)
IoU measures the overlap between the predicted bounding box and the ground truth:

```
IoU = Area of Overlap / Area of Union
```

- **IoU ≥ 0.50**: Loose match (PASCAL VOC standard)
- **IoU ≥ 0.75**: Strict match (requires precise localization)

### 5.2 mAP (Mean Average Precision)
The primary metric for object detection, computed by:
1. For each class, compute Precision-Recall curve
2. Calculate Average Precision (AP) as the area under the PR curve
3. Mean AP = average of AP across all 80 categories

### 5.3 COCO Evaluation Metrics (`evaluate.py`)
Our evaluation script computes the official COCO metrics:

| Metric | Description |
|--------|-------------|
| AP @[IoU=0.50:0.95] | Primary metric; averaged over 10 IoU thresholds |
| AP @[IoU=0.50] | PASCAL VOC-style AP (loose matching) |
| AP @[IoU=0.75] | Strict AP (requires precise boxes) |
| AP (small) | AP for small objects (area < 32²) |
| AP (medium) | AP for medium objects (32² < area < 96²) |
| AP (large) | AP for large objects (area > 96²) |
| AR @[max=1] | Average Recall with at most 1 detection per image |
| AR @[max=10] | Average Recall with at most 10 detections |
| AR @[max=100] | Average Recall with at most 100 detections |

### 5.4 Expected Performance
The pre-trained Faster R-CNN (ResNet-50-FPN) achieves approximately:
- **mAP @[0.50:0.95]**: ~0.370
- **mAP @[0.50]**: ~0.583
- **mAP @[0.75]**: ~0.395

## 6. Implementation Summary

| File | Purpose |
|------|---------|
| `models/model.py` | Defines and loads the Faster R-CNN with ResNet-50+FPN backbone |
| `utils/dataset.py` | Custom COCO Dataset class and DataLoader with preprocessing |
| `utils/labels.py` | 91 COCO category names for label decoding |
| `train.py` | Complete training loop with checkpointing and loss logging |
| `evaluate.py` | Computes official COCO mAP metrics on the validation set |
| `detect.py` | Real-time inference on images, videos, or webcam streams |
| `visualize.py` | Downloads sample images and generates annotated output |
| `download_dataset.py` | Automates COCO 2017 download and extraction |

## 7. How to Run

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Real-time Webcam Demo (no dataset needed)
```bash
python detect.py --webcam --output result.mp4
```

### Step 3: Test on an Image or Video
```bash
python detect.py --image path/to/image.jpg --output res_image.jpg
python detect.py --video path/to/media.mp4 --output res_video.mp4
```

### Step 4: Generate Sample Outputs (no dataset needed)
```bash
python visualize.py
```

### Step 5: Download COCO Dataset (for training / evaluation)
```bash
python download_dataset.py --val_only    # Validation set only (~1.2 GB)
python download_dataset.py               # Full dataset (~19 GB)
```

### Step 6: Train the Model
```bash
python train.py --epochs 5 --batch_size 2
```

### Step 7: Evaluate the Model
```bash
python evaluate.py                                            # Pre-trained weights
python evaluate.py --weights ./checkpoints/best_model.pth    # Custom weights
```

## 8. Common Errors and Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `CUDA Out of Memory` | GPU VRAM exhausted | Reduce `--batch_size` to 1 |
| `pycocotools install failure` | Missing C++ compiler (Windows) | Install Visual C++ Build Tools |
| `Dataset Load Error` | Wrong JSON path | Verify `--ann_file` path matches annotations |
| `Low FPS during webcam` | Running on CPU | Install CUDA-enabled PyTorch; remove `--cpu` flag |
| `ModuleNotFoundError` | Missing `__init__.py` | Ensure `models/__init__.py` and `utils/__init__.py` exist |
| `FileNotFoundError` on image | Corrupted dataset download | Re-download using `download_dataset.py --delete_zips` |

## 9. Results & Observations
- The pre-trained Faster R-CNN accurately detects common objects (people, cars, animals) with high confidence
- Detection speed on GPU: ~5-10 FPS (sufficient for real-time demo)
- Detection speed on CPU: ~0.5-1 FPS (significantly slower)
- Small objects (< 32×32 pixels) are harder to detect — this is a known limitation
- The model handles occlusion and overlapping objects reasonably well via NMS

## 10. Conclusion & Future Scope
The deep learning approach provides unmatched robustness to object detection compared to traditional computer vision approaches (like Haar Cascades or HOG + SVM). Faster R-CNN with ResNet-50+FPN provides high-accuracy bounding boxes suitable for environments where precision is crucial.

### Future Scope
- **Faster Architectures**: Migrate to YOLOv8 or EfficientDet for real-time edge deployment
- **Instance Segmentation**: Extend to Mask R-CNN for pixel-level object masks
- **Custom Domains**: Fine-tune on domain-specific datasets (medical imaging, autonomous driving, agriculture)
- **Model Compression**: Apply quantization and pruning for mobile deployment
- **Data Augmentation**: Implement RandomHorizontalFlip, RandomCrop, Mosaic augmentation to improve accuracy

## 11. References
1. Ren, S., He, K., Girshick, R., & Sun, J. (2015). "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks." *NeurIPS*.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). "Deep Residual Learning for Image Recognition." *CVPR*.
3. Lin, T.Y., et al. (2014). "Microsoft COCO: Common Objects in Context." *ECCV*.
4. Lin, T.Y., et al. (2017). "Feature Pyramid Networks for Object Detection." *CVPR*.
5. PyTorch Documentation: https://pytorch.org/vision/stable/models.html#faster-r-cnn
6. COCO Dataset: https://cocodataset.org/
