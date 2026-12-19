"""Score the private preview detector on one labeled YOLO split."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from inference.detector import RabbitDetector


def read_boxes(path, size):
    boxes = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        label, x, y, w, h = map(float, line.split())
        if label != 0 or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{path}:{number} invalid rabbit box")
        boxes.append(np.array([x - w/2, y - h/2, x + w/2, y + h/2]) * np.tile(size, 2))
    return boxes


def iou(a, b):
    intersection = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
    return intersection / union


def score(detector, images, labels):
    matches = predictions = targets = 0
    for image in images:
        with Image.open(image) as frame:
            remaining = read_boxes(labels / (image.stem + ".txt"), frame.size)
            boxes = detector.detect(frame.convert("RGB"))
        targets += len(remaining)
        predictions += len(boxes)
        # The preview returns boxes in descending confidence order.
        for box in boxes:
            if not remaining:
                break
            overlaps = [iou(box, target) for target in remaining]
            if max(overlaps) >= 0.5:
                remaining.pop(int(np.argmax(overlaps)))
                matches += 1
    return matches, predictions - matches, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("split")
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    folder = args.dataset / "images" / args.split
    images = sorted(folder.glob("*.jpg"))
    if not images:
        parser.error(f"No .jpg frames in {folder}")
    for model in args.models:
        hits, false, total = score(RabbitDetector(model), images, args.dataset / "labels" / args.split)
        print(f"{model}  {len(images)} frames  {hits}/{total} matches  {false} false positives")


if __name__ == "__main__":
    main()
