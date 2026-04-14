"""
Faster R-CNN Model Definition with ResNet-50 + FPN Backbone

This module provides the model factory function for creating a Faster R-CNN
object detection model. The architecture consists of three main components:

    1. Backbone (ResNet-50 + Feature Pyramid Network):
       - ResNet-50 extracts hierarchical visual features from the input image
       - FPN combines multi-scale features for detecting objects of all sizes

    2. Region Proposal Network (RPN):
       - Slides a small network over backbone feature maps
       - Generates candidate object bounding boxes (proposals)
       - Predicts objectness scores (is there an object or not?)

    3. RoI (Region of Interest) Heads:
       - Pools features from proposals into fixed-size representations
       - Classifies each proposal into one of the target categories
       - Refines bounding box coordinates via regression

The pre-trained model is trained on the COCO 2017 dataset with 91 classes
(80 object categories + 1 background + 10 supercategory placeholders).
"""

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def get_model(num_classes=91, pretrained=True):
    """
    Creates a Faster R-CNN model with a ResNet-50-FPN backbone.

    Args:
        num_classes (int): Number of output classes INCLUDING background.
                           COCO default = 91 (80 categories + background + gaps).
        pretrained (bool): If True, loads weights pre-trained on COCO 2017.
                           If False, creates an untrained model (random weights).

    Returns:
        torch.nn.Module: The Faster R-CNN model ready for training or inference.

    Technical Details:
        - Input: List of 3-channel (RGB) tensors scaled to [0, 1]
        - Training output: Dict of losses (classification, box_reg, objectness, rpn_box_reg)
        - Inference output: List of dicts with 'boxes', 'labels', 'scores' per image
    """
    if pretrained:
        # Load a model pre-trained on COCO 2017 dataset
        # FasterRCNN_ResNet50_FPN_Weights.DEFAULT corresponds to COCO_V1 weights
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        model = fasterrcnn_resnet50_fpn(weights=weights)

        # If training on a custom dataset with different number of classes,
        # we need to replace the classification head (box predictor)
        if num_classes != 91:
            # Get the number of input features for the box predictor
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            # Replace the pre-trained head with a new one for our class count
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

        print(f"[Model] Loaded pre-trained Faster R-CNN (ResNet-50 + FPN)")
        print(f"        Classes: {num_classes} | Pretrained on COCO: Yes")
    else:
        # Load an untrained model (random initialization)
        model = fasterrcnn_resnet50_fpn(weights=None, num_classes=num_classes)
        print(f"[Model] Loaded untrained Faster R-CNN (ResNet-50 + FPN)")
        print(f"        Classes: {num_classes} | Pretrained: No")

    return model


def count_parameters(model):
    """
    Count the total and trainable parameters in the model.

    Returns:
        tuple: (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_model_summary(model):
    """Prints a detailed summary of the model architecture and parameter count."""
    total, trainable = count_parameters(model)

    print(f"\n{'='*60}")
    print(f" Faster R-CNN Architecture Summary")
    print(f"{'='*60}")
    print(f"  1. Backbone: ResNet-50 with Feature Pyramid Network (FPN)")
    print(f"     - Extracts deep, multi-scale feature maps from the input image")
    print(f"     - Skip connections solve vanishing gradient problem")
    print(f"")
    print(f"  2. Region Proposal Network (RPN)")
    print(f"     - Generates candidate bounding boxes (anchors)")
    print(f"     - Predicts objectness scores for each anchor")
    print(f"     - Uses 3 scales × 3 aspect ratios = 9 anchors per location")
    print(f"")
    print(f"  3. RoI Heads (Box Predictor)")
    print(f"     - RoI Align pools features to fixed 7×7 spatial size")
    print(f"     - Two FC layers classify objects and refine bounding boxes")
    print(f"")
    print(f"  Parameters: {total:,} total | {trainable:,} trainable")
    print(f"{'='*60}")


if __name__ == "__main__":
    # Demo: load model and print summary
    model = get_model()
    print_model_summary(model)
