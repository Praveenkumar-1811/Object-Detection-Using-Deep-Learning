"""
COCO 2017 Dataset Download Helper

This script automates the download and extraction of the COCO 2017 dataset
used for training and evaluating the Faster R-CNN object detection model.

The COCO 2017 dataset includes:
    - Train images (118K images, ~18GB)
    - Val images   (5K images, ~1GB)
    - Annotations  (instances, captions, keypoints — ~241MB)

Usage:
    python download_dataset.py              # Download everything
    python download_dataset.py --val_only   # Download only validation set (smaller)
"""

import os
import sys
import zipfile
import argparse
import urllib.request
from tqdm import tqdm

# Official COCO 2017 URLs
COCO_URLS = {
    "train_images": "http://images.cocodataset.org/zips/train2017.zip",       # ~18 GB
    "val_images":   "http://images.cocodataset.org/zips/val2017.zip",          # ~1 GB
    "annotations":  "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",  # ~241 MB
}


class DownloadProgressBar(tqdm):
    """Progress bar for urllib downloads."""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url, filepath):
    """Download a file with a progress bar."""
    print(f"\n  Downloading: {os.path.basename(filepath)}")
    print(f"  URL: {url}")
    
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc="  Progress") as t:
        urllib.request.urlretrieve(url, filename=filepath, reporthook=t.update_to)
    
    print(f"  [OK] Downloaded: {filepath}")


def extract_zip(filepath, extract_to):
    """Extract a zip file."""
    print(f"  Extracting: {os.path.basename(filepath)} -> {extract_to}")
    with zipfile.ZipFile(filepath, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"  [OK] Extracted successfully")


def main(args):
    dataset_dir = args.dataset_dir
    os.makedirs(dataset_dir, exist_ok=True)

    print(f"{'='*60}")
    print(f" COCO 2017 Dataset Downloader")
    print(f"{'='*60}")
    print(f"  Target directory: {os.path.abspath(dataset_dir)}")
    
    if args.val_only:
        print(f"  Mode: Validation set only (~1.2 GB)")
        download_keys = ["val_images", "annotations"]
    else:
        print(f"  Mode: Full dataset (train + val + annotations, ~19 GB)")
        download_keys = ["train_images", "val_images", "annotations"]
    
    print(f"{'='*60}\n")

    for key in download_keys:
        url = COCO_URLS[key]
        zip_name = url.split('/')[-1]
        zip_path = os.path.join(dataset_dir, zip_name)

        # Check if already extracted
        expected_dir = zip_name.replace('.zip', '')
        if expected_dir == "annotations_trainval2017":
            expected_dir = "annotations"
        
        extract_path = os.path.join(dataset_dir, expected_dir)
        if os.path.exists(extract_path) and os.listdir(extract_path):
            print(f"  [SKIP] {key} already exists at {extract_path}")
            continue

        # Download
        if not os.path.exists(zip_path):
            download_file(url, zip_path)
        else:
            print(f"  [SKIP] Zip already downloaded: {zip_path}")

        # Extract
        extract_zip(zip_path, dataset_dir)

        # Optionally delete zip to save space
        if args.delete_zips:
            os.remove(zip_path)
            print(f"  Deleted zip: {zip_path}")

    # Verify
    print(f"\n{'='*60}")
    print(f" Download Complete! Dataset structure:")
    print(f"{'='*60}")
    for root, dirs, files in os.walk(dataset_dir):
        level = root.replace(dataset_dir, '').count(os.sep)
        indent = '  ' * (level + 1)
        print(f"{indent}{os.path.basename(root)}/")
        if level < 1:
            subindent = '  ' * (level + 2)
            file_count = len(files)
            if file_count > 5:
                print(f"{subindent}({file_count} files)")
            else:
                for f in files:
                    print(f"{subindent}{f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download COCO 2017 dataset for object detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--dataset_dir', type=str, default='./dataset',
                        help='Directory to download and extract the dataset')
    parser.add_argument('--val_only', action='store_true',
                        help='Download only the validation set (smaller, ~1.2 GB)')
    parser.add_argument('--delete_zips', action='store_true',
                        help='Delete zip files after extraction to save disk space')
    
    args = parser.parse_args()
    main(args)
