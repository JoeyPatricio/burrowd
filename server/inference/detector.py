"""Single-class YOLO detector for the private MJPEG preview."""
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps


def rabbit_boxes(prediction: np.ndarray, threshold: float = 0.15) -> list[np.ndarray]:
    # Raw YOLO output is [1, 5, anchors] with center, size and one class score.
    x, y, w, h, scores = prediction[0]
    keep = np.flatnonzero(scores >= threshold)
    order = keep[np.argsort(-scores[keep])]
    boxes = np.stack((x - w / 2, y - h / 2, x + w / 2, y + h / 2), axis=1)
    area = w * h
    selected = []
    while order.size:
        i, order = order[0], order[1:]
        selected.append(boxes[i])
        start = np.maximum(boxes[i, :2], boxes[order, :2])
        end = np.minimum(boxes[i, 2:], boxes[order, 2:])
        overlap = np.maximum(end - start, 0).prod(axis=1)
        order = order[overlap <= 0.5 * (area[i] + area[order] - overlap)]
    return selected


class RabbitDetector:
    def __init__(self, path: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.size = self.input.shape[-1]
        if (not isinstance(self.size, int) or self.input.shape != [1, 3, self.size, self.size]
                or self.session.get_outputs()[0].shape[:2] != [1, 5]):
            raise ValueError("Expected a square single-class YOLO export without embedded NMS")

    def detect(self, frame: Image.Image) -> list[np.ndarray]:
        # Preserve aspect ratio and undo the same padding before drawing.
        view = ImageOps.pad(frame, (self.size, self.size), Image.Resampling.BILINEAR, (114, 114, 114))
        pixels = np.asarray(view, dtype=np.float32)
        batch = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None] / 255)
        prediction = self.session.run(None, {self.input.name: batch})[0]
        boxes = rabbit_boxes(prediction)
        scale = self.size / max(frame.size)
        padding = np.round((self.size - np.round(np.array(frame.size) * scale)) / 2)
        for box in boxes:
            box -= np.tile(padding, 2)
            box /= scale
        return boxes

    def annotate(self, jpeg: bytes) -> bytes:
        frame = Image.open(BytesIO(jpeg), formats=["JPEG"]).convert("RGB")
        boxes = self.detect(frame)
        if not boxes:
            return jpeg
        draw = ImageDraw.Draw(frame)
        for box in boxes:
            draw.rectangle(box.tolist(), outline="#54ff9b", width=2)
        result = BytesIO()
        frame.save(result, "JPEG", quality=90)
        return result.getvalue()
