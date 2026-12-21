"""Compare cached detections with independently marked zone visits."""
import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.zone_visits import FPS, summarize, validate_zones


def score_visits(expected, detected):
    # Both lists contain disjoint half-open intervals in sample bins.
    matched = set()
    overlaps = Counter()
    splits = 0
    for start, end in expected:
        count = 0
        found = False
        for i, (left, right) in enumerate(detected):
            intersection = min(end, right) - max(start, left)
            if intersection <= 0:
                continue
            count += 1
            overlaps[i] += 1
            union = max(end, right) - min(start, left)
            if not found and 2 * intersection >= union and i not in matched:
                matched.add(i)
                found = True
        splits += count > 1
    return Counter(matched=len(matched), missed=len(expected) - len(matched),
                   extra=len(detected) - len(matched), splits=splits,
                   merges=sum(n > 1 for n in overlaps.values()))


def score(reference, path):
    zones = validate_zones(reference["zones"])
    remaining = reference["clips"].copy()
    if not remaining:
        raise ValueError("No reviewed clips")
    totals = {}
    with path.open() as rows:
        for row in rows:
            clip = json.loads(row)
            name = Path(clip["clip"]).name
            if name not in remaining:
                raise ValueError(f"Unexpected or duplicate clip: {name}")
            if clip["fps"] != FPS or not clip["samples"]:
                raise ValueError(f"Expected samples at {FPS} FPS in {name}")
            bins = [tick for tick, _ in clip["samples"]]
            available = set(bins)
            if bins != sorted(available) or bins[0] < 0:
                raise ValueError(f"Invalid sample order in {name}")
            reviewed = remaining.pop(name)
            if not reviewed or not reviewed.keys() <= zones.keys():
                raise ValueError(f"Missing or unknown review zones in {name}")
            summary = summarize(clip["samples"], zones)
            for zone, expected in reviewed.items():
                if not isinstance(expected, list):
                    raise ValueError(f"Expected a visit list in {name} for {zone}")
                previous = 0
                for start, end in expected:
                    if not (type(start) is int and type(end) is int
                            and previous <= start < end <= bins[-1] + 1
                            and all(tick in available for tick in range(start, end))):
                        raise ValueError(f"Invalid visit in {name} for {zone}: {start}, {end}")
                    previous = end
                detected = [[round(a * FPS), round(b * FPS)] for a, b in summary[zone]["visits"]]
                counts = score_visits(expected, detected)
                counts["clips"] = 1
                totals.setdefault(zone, Counter()).update(counts)
    if remaining:
        raise ValueError(f"Missing detections for {', '.join(remaining)}")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("detections", type=Path, nargs="+")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    for path in args.detections:
        print(json.dumps({"file": str(path), "zones": score(reference, path)}))


if __name__ == "__main__":
    main()
