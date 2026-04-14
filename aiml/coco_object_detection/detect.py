"""
Object Detection Inference Script — Faster R-CNN

This script performs real-time object detection using a pre-trained (or custom-trained)
Faster R-CNN model. It supports three input modes:

    1. Image:  Detect objects in a single image file
    2. Video:  Detect objects frame-by-frame in a video file
    3. Webcam: Live real-time detection via the computer's webcam

Each detected object is drawn with a colored bounding box and a label showing
the class name and confidence score.

Usage:
    python detect.py --webcam                              # Live webcam detection
    python detect.py --image path/to/photo.jpg             # Single image
    python detect.py --video path/to/clip.mp4 --output out.mp4  # Video with saved output
    python detect.py --webcam --threshold 0.7              # Higher confidence cutoff
    python detect.py --image test.jpg --weights ./checkpoints/best_model.pth  # Custom model
"""

import torch
import cv2
import argparse
import numpy as np
from torchvision.transforms import functional as F

from models.model import get_model
from utils.labels import COCO_INSTANCE_CATEGORY_NAMES

# Color palette for bounding boxes (BGR for OpenCV)
BOX_COLORS = [
    (46, 204, 113),   # Emerald
    (52, 152, 219),   # Blue
    (231, 76, 60),    # Red
    (241, 196, 15),   # Yellow
    (155, 89, 182),   # Purple
    (26, 188, 156),   # Turquoise
    (230, 126, 34),   # Orange
    (149, 165, 166),  # Silver
    (22, 160, 133),   # Teal
    (192, 57, 43),    # Crimson
]


def get_predictions(model, image_tensor, device, threshold):
    """
    Run inference on a single image and filter low-confidence predictions.

    Args:
        model: Faster R-CNN model (will be set to eval mode).
        image_tensor: Input image as a [C, H, W] float tensor in [0, 1].
        device: torch.device for computation.
        threshold: Minimum confidence score to keep a detection.

    Returns:
        boxes (np.ndarray):  Nx4 array of [x1, y1, x2, y2] bounding boxes.
        labels (np.ndarray): N-length array of integer class IDs.
        scores (np.ndarray): N-length array of confidence scores.
    """
    model.eval()
    with torch.no_grad():
        prediction = model([image_tensor.to(device)])[0]

    boxes = prediction['boxes'].cpu().numpy()
    labels = prediction['labels'].cpu().numpy()
    scores = prediction['scores'].cpu().numpy()

    # Filter out boxes below the confidence threshold
    valid_indices = scores >= threshold
    boxes = boxes[valid_indices]
    labels = labels[valid_indices]
    scores = scores[valid_indices]

    return boxes, labels, scores


def draw_boxes(image, boxes, labels, scores):
    """
    Draw bounding boxes and labels on the image.

    Args:
        image: BGR numpy array (OpenCV format).
        boxes: Nx4 array of [x1, y1, x2, y2].
        labels: N-length array of class IDs.
        scores: N-length array of confidence scores.

    Returns:
        image: Annotated BGR numpy array.
    """
    for box, label, score in zip(boxes, labels, scores):
        color = BOX_COLORS[int(label) % len(BOX_COLORS)]
        pt1 = (int(box[0]), int(box[1]))
        pt2 = (int(box[2]), int(box[3]))

        # Draw bounding box rectangle
        cv2.rectangle(image, pt1, pt2, color=color, thickness=2)

        # Get class name safely
        if label < len(COCO_INSTANCE_CATEGORY_NAMES):
            class_name = COCO_INSTANCE_CATEGORY_NAMES[label]
        else:
            class_name = f"class_{label}"

        text = f"{class_name}: {score:.2f}"

        # Draw label background for readability
        (text_width, text_height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        bg_pt1 = (pt1[0], pt1[1] - text_height - baseline - 5)
        bg_pt2 = (pt1[0] + text_width, pt1[1])
        cv2.rectangle(image, bg_pt1, bg_pt2, color=color, thickness=-1)
        cv2.putText(image, text, (pt1[0], pt1[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return image


def process_video(model, device, threshold, source, output_path=None):
    """
    Run object detection on a video stream (file or webcam).

    Args:
        model: Faster R-CNN model.
        device: torch.device.
        threshold: Confidence threshold.
        source: Video file path or camera index (0 = default webcam).
        output_path: Optional path to save the annotated video.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        return

    # Video Writer setup
    out_writer = None
    if output_path is not None:
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps > 0 else 30  # Default for webcam

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    print("Starting video stream. Press 'q' to quit.")
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR (OpenCV) -> RGB (PyTorch)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_tensor = F.to_tensor(frame_rgb)

        # Get predictions
        boxes, labels, scores = get_predictions(model, image_tensor, device, threshold)

        # Draw boxes on the original BGR frame
        result_frame = draw_boxes(frame, boxes, labels, scores)

        # Add FPS counter overlay
        frame_count += 1
        info_text = f"Detections: {len(boxes)} | Threshold: {threshold}"
        cv2.putText(result_frame, info_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show on screen
        cv2.imshow("Object Detection - Faster R-CNN", result_frame)

        # Write to file
        if out_writer is not None:
            out_writer.write(result_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if out_writer is not None:
        out_writer.release()
        print(f"Saved output video -> {output_path}")
    cv2.destroyAllWindows()
    print(f"Processed {frame_count} frames.")


def process_image(model, device, threshold, image_path, output_path=None):
    """
    Run object detection on a single image file.

    Args:
        model: Faster R-CNN model.
        device: torch.device.
        threshold: Confidence threshold.
        image_path: Path to the input image.
        output_path: Optional path to save the annotated image.
    """
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Could not load image: {image_path}")
        return

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_tensor = F.to_tensor(frame_rgb)

    boxes, labels, scores = get_predictions(model, image_tensor, device, threshold)

    print(f"\nDetected {len(boxes)} object(s) in '{image_path}':")
    for box, label, score in zip(boxes, labels, scores):
        name = COCO_INSTANCE_CATEGORY_NAMES[label] if label < len(COCO_INSTANCE_CATEGORY_NAMES) else f"class_{label}"
        print(f"  • {name:20s} (confidence: {score:.2f})  box: [{box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f}]")

    result_frame = draw_boxes(frame, boxes, labels, scores)

    # Display
    cv2.imshow("Detection Result", result_frame)

    if output_path:
        cv2.imwrite(output_path, result_frame)
        print(f"\nSaved annotated image -> {output_path}")

    print("Press any key to close the window.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main(args):
    """Main inference entry point."""
    device = torch.device('cuda') if torch.cuda.is_available() and not args.cpu else torch.device('cpu')

    print(f"{'='*60}")
    print(f" Object Detection — Faster R-CNN Inference")
    print(f"{'='*60}")
    print(f"  Device    : {device}")
    print(f"  Threshold : {args.threshold}")
    print(f"{'='*60}\n")

    # Load the pre-trained model
    # For academic/demo: pretrained=True uses COCO weights directly
    model = get_model(pretrained=True)

    # Optionally load custom-trained weights
    if args.weights:
        print(f"Loading custom weights from: {args.weights}")
        model.load_state_dict(torch.load(args.weights, map_location=device))

    model.to(device)

    # Dispatch to the appropriate handler
    if args.image:
        process_image(model, device, args.threshold, args.image, args.output)
    elif args.video:
        process_video(model, device, args.threshold, args.video, args.output)
    elif args.webcam:
        process_video(model, device, args.threshold, 0, args.output)
    else:
        print("[ERROR] Please specify an input source:")
        print("  --image path/to/image.jpg")
        print("  --video path/to/video.mp4")
        print("  --webcam")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Object Detection Inference (Faster R-CNN)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--image', type=str, help='Path to input image')
    parser.add_argument('--video', type=str, help='Path to input video')
    parser.add_argument('--webcam', action='store_true', help='Use webcam as input')
    parser.add_argument('--output', type=str, help='Output path to save result (e.g., out.mp4 or out.jpg)')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Confidence threshold for filtering detections')
    parser.add_argument('--weights', type=str,
                        help='Path to custom trained weights .pth file (optional)')
    parser.add_argument('--cpu', action='store_true', help='Force CPU usage')

    args = parser.parse_args()
    main(args)
