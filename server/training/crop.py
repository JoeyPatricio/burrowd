"""Rabbit-centered crop for the `crop` cache view.

The rabbit detector (inference/detector.py) runs on every sampled frame and
RabbitCrop turns its boxes into one square per frame:

  - Follow the box nearest the last followed one. The first is the box nearest
    the frame center, the ethogram's focal animal rule.
  - The side is CONTEXT times the median longest box side over the last HISTORY
    detections, at least MIN_SIDE, so it doesn't jump with the rabbit's pose.
  - Hold the square through missed detections. After HISTORY misses in a row,
    or before the first detection, use the full frame.

It only looks at past frames, so the agent can run the same rule live. The agent
doesn't yet, so crop heads can't be exported. crossval.py runs crop as the
paired `gru@crop` arm.
"""
import hashlib
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from inference.detector import RabbitDetector
from shared.frames import FRAME_SECONDS, FRAME_SIZE, get_duration, read_frames, sample_timestamps

DETECTOR = Path(__file__).resolve().parent.parent / "models" / "rabbit.onnx"
FRAME_W, FRAME_H = 640, 360  # the size recordings are saved at
CONTEXT = 1.5
MIN_SIDE = 80
HISTORY = 8


def crop_params(detector: Path) -> dict:
    """Recorded in every crop manifest, so results trace to the rule and detector."""
    return {"context": CONTEXT, "min_side": MIN_SIDE, "history": HISTORY,
            "detector_sha256": hashlib.sha256(detector.read_bytes()).hexdigest()}


class RabbitCrop:
    def __init__(self):
        self.center = np.array([FRAME_W / 2, FRAME_H / 2])
        self.sides: deque[float] = deque(maxlen=HISTORY)
        self.misses = 0

    def update(self, boxes: list[np.ndarray]) -> tuple[int, int, int] | None:
        """(left, top, side) for the next frame, or None for the full frame."""
        if boxes:
            box = min(boxes, key=lambda b: np.hypot(*((b[:2] + b[2:]) / 2 - self.center)))
            self.center = (box[:2] + box[2:]) / 2
            self.sides.append(max(box[2:] - box[:2]))
            self.misses = 0
        else:
            self.misses += 1
        if not self.sides or self.misses > HISTORY:
            return None
        side = int(np.clip(CONTEXT * np.median(self.sides), MIN_SIDE, FRAME_H))
        left, top = np.clip(self.center - side / 2, 0, [FRAME_W - side, FRAME_H - side]).astype(int)
        return int(left), int(top), side


def crop_frames(frames: np.ndarray, detector: RabbitDetector) -> tuple[np.ndarray, list[bool]]:
    """[T, FRAME_H, FRAME_W, 3] uint8 in time order -> [T, 224, 224, 3] and which were cropped."""
    follow, out, cropped = RabbitCrop(), [], []
    for frame in frames:
        square = follow.update(detector.detect(Image.fromarray(frame)))
        if square is not None:
            left, top, side = square
            frame = frame[top:top + side, left:left + side]
        cropped.append(square is not None)
        out.append(cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_LINEAR))
    return np.stack(out), cropped


def cropped_sample(recording: str, n: int, detector: RabbitDetector) -> tuple[np.ndarray, float]:
    """The crop view of extract_frames(n, step=FRAME_SECONDS) and the share of frames cropped.

    Following starts at clip onset, where the focal animal is defined, so frames
    before the sample are decoded and then dropped.
    """
    times = sample_timestamps(get_duration(recording), n, step=FRAME_SECONDS)
    lead = [times[0] - k * FRAME_SECONDS for k in range(int(times[0] / FRAME_SECONDS), 0, -1)]
    frames = np.stack(read_frames(recording, lead + times, FRAME_W, FRAME_H))
    out, cropped = crop_frames(frames, detector)
    return out[len(lead):], float(np.mean(cropped[len(lead):]))
