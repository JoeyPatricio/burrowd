"""Estimate shared zone occupancy from short, fixed-camera recordings."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from inference.detector import RabbitDetector
from shared.frames import decode_selected

FPS = 5
WIDTH, HEIGHT = 640, 360


def load_zones(path):
    zones = json.loads(path.read_text())
    if not zones:
        raise ValueError("Expected at least one zone")
    return validate_zones(zones)


def validate_zones(zones):
    if not isinstance(zones, dict):
        raise ValueError("Expected a JSON object mapping zone names to rectangles")
    for name, rect in zones.items():
        if not name.strip() or name != name.strip():
            raise ValueError("Zone names must be nonempty and trimmed")
        if (not isinstance(rect, list) or len(rect) != 4
                or not all(type(v) in (int, float) for v in rect)
                or not (0 <= rect[0] < rect[2] <= 1 and 0 <= rect[1] < rect[3] <= 1)):
            raise ValueError(f"Invalid normalized rectangle for {name!r}")
    return zones


def summarize(samples, zones):
    result = {}
    for name, (left, top, right, bottom) in zones.items():
        visits = []
        previous = None
        active = None
        for tick, boxes in samples:
            # Bridge up to two detector misses, never a missing video sample.
            if previous is None or tick != previous + 1:
                active = None
            previous = tick
            if not any(left <= (x1 + x2) / 2 < right and top < y2 <= bottom
                       for x1, _, x2, y2 in boxes):
                continue
            if active is None or tick - active[-1] > 3:
                active = []
                visits.append(active)
            active.append(tick)
        confirmed = [ticks for ticks in visits if len(ticks) >= 2]
        result[name] = {
            "observed_seconds": sum(map(len, confirmed)) / FPS,
            "visits": [[ticks[0] / FPS, (ticks[-1] + 1) / FPS] for ticks in confirmed],
        }
    return result


def analyze(path, detector, zones):
    # Select one real frame per time bin. The fps filter would fill camera gaps.
    selection = f"isnan(prev_t)+gt(floor(t*{FPS}),floor(prev_t*{FPS}))"
    times, frames = decode_selected(str(path), selection, WIDTH, HEIGHT)
    samples = []
    for timestamp, frame in zip(times, frames, strict=True):
        normalized = []
        for box in detector.detect(Image.fromarray(frame)):
            x1, y1, x2, y2 = np.clip(box / [WIDTH, HEIGHT, WIDTH, HEIGHT], 0, 1).tolist()
            if x1 < x2 and y1 < y2:
                normalized.append([x1, y1, x2, y2])
        samples.append((int(timestamp * FPS), normalized))
    return {"clip": str(path), "fps": FPS, "samples": samples, "zones": summarize(samples, zones)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("zones", type=Path)
    parser.add_argument("clips", nargs="+", type=Path)
    args = parser.parse_args()
    zones = load_zones(args.zones)
    detector = RabbitDetector(args.model)
    for path in args.clips:
        print(json.dumps(analyze(path, detector, zones)), flush=True)


if __name__ == "__main__":
    main()
