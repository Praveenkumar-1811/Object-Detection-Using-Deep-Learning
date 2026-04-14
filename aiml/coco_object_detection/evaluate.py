"""
Evaluation Script for Faster R-CNN on COCO Validation Set

This script evaluates a trained (or pre-trained) Faster R-CNN model on the
COCO 2017 validation set using the official COCO evaluation metrics:

    - AP (Average Precision) at IoU=0.50:0.95
    - AP at IoU=0.50  (PASCAL VOC style)
    - AP at IoU=0.75  (strict overlap)
    - AP for small, medium, and large objects
    - AR (Average Recall) at different detection counts

Usage:
    python evaluate.py
    python evaluate.py --weights ./checkpoints/best_model.pth
    python evaluate.py --max_images 100
"""

import torch
import argparse
import os
import time
import json
import numpy as np
from tqdm import tqdm

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from models.model import get_model
from utils.dataset import get_dataloader


def evaluate(model, data_loader, device, coco_gt, max_images=None):
    """
    Run model inference on the validation set and collect predictions
    in COCO result format for evaluation.

    Args:
        model: Faster R-CNN model in eval mode.
        data_loader: DataLoader for validation images.
        device: torch.device (cuda or cpu).
        coco_gt: COCO ground-truth object for the validation annotations.
        max_images: Maximum number of images to evaluate (None = all).

    Returns:
        list: List of prediction dicts in COCO results format.
    """
    model.eval()
    results = []
    images_processed = 0

    print(f"\nRunning inference on validation set...")
    with torch.no_grad():
        for images, targets in tqdm(data_loader, desc="Evaluating"):
            images_tensor = [img.to(device) for img in images]
            outputs = model(images_tensor)

            for target, output in zip(targets, outputs):
                image_id = target["image_id"].item()

                boxes = output["boxes"].cpu().numpy()
                scores = output["scores"].cpu().numpy()
                labels = output["labels"].cpu().numpy()

                for box, score, label in zip(boxes, scores, labels):
                    # Convert [x1, y1, x2, y2] back to COCO [x, y, w, h]
                    x1, y1, x2, y2 = box.tolist()
                    w = x2 - x1
                    h = y2 - y1

                    results.append({
                        "image_id": image_id,
                        "category_id": int(label),
                        "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                        "score": round(float(score), 4),
                    })

                images_processed += 1
                if max_images and images_processed >= max_images:
                    return results

    return results


def run_coco_eval(coco_gt, results, output_dir=None):
    """
    Run the official COCO evaluation using pycocotools.

    Args:
        coco_gt: COCO ground-truth object.
        results: List of prediction dicts.
        output_dir: Optional directory to save evaluation results.

    Returns:
        dict: Dictionary of evaluation metrics.
    """
    if len(results) == 0:
        print("[WARNING] No detections were made. Cannot compute metrics.")
        return {}

    # Load results into COCO result object
    coco_dt = coco_gt.loadRes(results)

    # Run evaluation
    coco_eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()

    print(f"\n{'='*60}")
    print(f" COCO Evaluation Results")
    print(f"{'='*60}")
    coco_eval.summarize()

    # Extract metrics into a dictionary
    metrics = {
        "AP_IoU_0.50:0.95": round(coco_eval.stats[0], 4),
        "AP_IoU_0.50": round(coco_eval.stats[1], 4),
        "AP_IoU_0.75": round(coco_eval.stats[2], 4),
        "AP_small": round(coco_eval.stats[3], 4),
        "AP_medium": round(coco_eval.stats[4], 4),
        "AP_large": round(coco_eval.stats[5], 4),
        "AR_max_1": round(coco_eval.stats[6], 4),
        "AR_max_10": round(coco_eval.stats[7], 4),
        "AR_max_100": round(coco_eval.stats[8], 4),
        "AR_small": round(coco_eval.stats[9], 4),
        "AR_medium": round(coco_eval.stats[10], 4),
        "AR_large": round(coco_eval.stats[11], 4),
    }

    # Print user-friendly summary
    print(f"\n{'─'*60}")
    print(f"  Key Metrics Summary")
    print(f"{'─'*60}")
    print(f"  mAP @[IoU=0.50:0.95] : {metrics['AP_IoU_0.50:0.95']:.4f}")
    print(f"  mAP @[IoU=0.50]      : {metrics['AP_IoU_0.50']:.4f}")
    print(f"  mAP @[IoU=0.75]      : {metrics['AP_IoU_0.75']:.4f}")
    print(f"  AR  @[max=100 dets]  : {metrics['AR_max_100']:.4f}")
    print(f"{'─'*60}")

    # Save metrics to JSON
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        metrics_path = os.path.join(output_dir, "eval_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\n  Metrics saved -> {metrics_path}")

    return metrics


def main(args):
    """Main evaluation entry point."""
    # Device
    device = torch.device('cuda') if torch.cuda.is_available() and not args.cpu else torch.device('cpu')
    print(f"{'='*60}")
    print(f" Model Evaluation — Faster R-CNN on COCO val2017")
    print(f"{'='*60}")
    print(f"  Device     : {device}")
    print(f"  Max Images : {args.max_images if args.max_images else 'ALL'}")
    print(f"{'='*60}")

    # Check dataset existence
    if not os.path.exists(args.data_dir):
        print(f"\n[ERROR] Validation images not found: {args.data_dir}")
        print("Download COCO 2017 val images from https://cocodataset.org/#download")
        return

    if not os.path.exists(args.ann_file):
        print(f"\n[ERROR] Annotation file not found: {args.ann_file}")
        return

    # Load model
    model = get_model(pretrained=True)
    if args.weights:
        print(f"Loading custom weights: {args.weights}")
        model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device)

    # Load data
    data_loader = get_dataloader(
        args.data_dir, args.ann_file,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    # Ground truth for COCO eval
    coco_gt = COCO(args.ann_file)

    # Run inference
    start = time.time()
    results = evaluate(model, data_loader, device, coco_gt, max_images=args.max_images)
    inference_time = time.time() - start

    print(f"\n  Inference complete: {len(results)} detections in {inference_time:.1f}s")

    # Run official COCO evaluation
    metrics = run_coco_eval(coco_gt, results, args.output_dir)

    print(f"\n{'='*60}")
    print(f" Evaluation Complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate Faster R-CNN on COCO val2017",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--data_dir', type=str, default='./dataset/val2017',
                        help='Path to validation images')
    parser.add_argument('--ann_file', type=str, default='./dataset/annotations/instances_val2017.json',
                        help='Path to validation annotations JSON')
    parser.add_argument('--weights', type=str, default=None,
                        help='Path to custom trained weights (.pth file)')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for evaluation')
    parser.add_argument('--max_images', type=int, default=None,
                        help='Max images to evaluate (None = all)')
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Directory to save evaluation metrics')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU usage')

    args = parser.parse_args()
    main(args)
