"""Cache detections outside the server process and apply today's zone definitions on read."""
import hashlib
import json
import logging
import time
from datetime import date, timedelta
from statistics import median

import numpy as np
from PIL import Image

from app.config import DATA_DIR, MODELS_ONNX_DIR, RECORDINGS_DIR
from app.lib import holdout
from app.lib.camera_health import VIEW_SHAPE, view_moved, view_of
from app.lib.json_store import create_store
from app.lib.recording_name import is_recording_filename
from inference.detector import RabbitDetector
from scripts.zone_visits import FPS, HEIGHT, WIDTH, analyze, summarize
from shared.frames import decode_selected

MODEL = MODELS_ONNX_DIR / "rabbit.onnx"
CACHE = DATA_DIR / "heatmaps"
ZONE_VIEW = DATA_DIR / "zones.view"
zone_store = create_store(DATA_DIR, "zones.json", {})
review_store = create_store(DATA_DIR, "visit-reviews.json", {})


def recordings(day=None):
    for path in RECORDINGS_DIR.glob("recording-*.webm"):
        if not is_recording_filename(path.name) or path.name.startswith("recording-import-"):
            continue
        if not holdout.STAMP_RE.search(path.name):
            continue
        try:
            captured = holdout.capture_time(path.name, RECORDINGS_DIR)
        except ValueError:
            continue
        if day is not None and captured.date() != day:
            continue
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        yield captured, path, stat


def cache_path(path, stat, model_stamp):
    # Check for work without reading every clip's detections on each timer tick.
    key = f"{path.name}:{stat.st_mtime_ns}:{stat.st_size}:{model_stamp}"
    return CACHE / (hashlib.sha256(key.encode()).hexdigest() + ".json")


def model_stamp():
    try:
        return MODEL.stat().st_mtime_ns
    except FileNotFoundError:
        return None


def replace_bytes(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def load_view(path):
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    return np.frombuffer(data, dtype=np.uint8).reshape(VIEW_SHAPE) if data else None


def save_zone_view(view):
    """Remember where the camera pointed when the zones were drawn."""
    replace_bytes(ZONE_VIEW, b"" if view is None else view.tobytes())


def clip_view(path):
    # The median of one frame every two seconds drops people and rabbits passing through.
    _, frames = decode_selected(str(path), "isnan(prev_t)+gt(floor(t/2),floor(prev_t/2))", WIDTH, HEIGHT)
    return np.median([view_of(Image.fromarray(frame)) for frame in frames], axis=0).astype(np.uint8)


def camera_moved(cache, reference):
    view = None if reference is None else load_view(cache.with_suffix(".view"))
    return view is not None and view_moved(reference, view)


def usable_samples(path, stat, stamp, reference):
    """Cached detections, or None if the clip is unprocessed, unreadable or from a moved camera."""
    cache = cache_path(path, stat, stamp)
    try:
        samples = json.loads(cache.read_text())
    except FileNotFoundError:
        return None
    return None if samples is None or camera_moved(cache, reference) else samples


def trends(day: date, zones, periodic: bool):
    stamp = model_stamp()
    reference = load_view(ZONE_VIEW)
    days = {
        day - timedelta(days=i): {
            "total": 0, "processed": 0, "sampled_seconds": 0,
            "zones": dict.fromkeys(zones, 0),
        }
        for i in range(min(7, day.toordinal()))
    }
    for captured, path, stat in recordings():
        row = days.get(captured.date())
        if row is None or (periodic and not path.name.startswith("recording-periodic-")):
            continue
        row["total"] += 1
        samples = usable_samples(path, stat, stamp, reference)
        if samples is None:
            continue
        row["processed"] += 1
        row["sampled_seconds"] += len(samples) / FPS
        for name, summary in summarize(samples, zones).items():
            row["zones"][name] += summary["observed_seconds"]
    for row in days.values():
        row["sampled_seconds"] = round(row["sampled_seconds"], 1)
        row["zones"] = {name: round(seconds, 1) for name, seconds in row["zones"].items()}
    return [{"day": d.isoformat(), **row} for d, row in days.items()]


def visit_routine(day: date, zones):
    """The day's visits in scheduled clips, against the same hours on the seven days before it.

    Motion clips are left out because they favor activity. An hour needs two of its four
    scheduled clips. As in predictions.compare, a day must share half of today's hours, five
    days are needed, and a change is under half or over double the usual.
    """
    stamp = model_stamp()
    reference = load_view(ZONE_VIEW)
    days = [{} for _ in range(8)]
    total = used = 0
    for captured, path, stat in recordings():
        age = (day - captured.date()).days
        if not 0 <= age < 8 or not path.name.startswith("recording-periodic-"):
            continue
        total += age == 0
        samples = usable_samples(path, stat, stamp, reference)
        if not samples:
            continue
        used += age == 0
        hour = days[age].setdefault(captured.hour, {"clips": 0, "samples": 0, "visits": dict.fromkeys(zones, 0)})
        hour["clips"] += 1
        hour["samples"] += len(samples)
        for name, summary in summarize(samples, zones).items():
            hour["visits"][name] += len(summary["visits"])

    visits = {name: sum(hour["visits"][name] for hour in days[0].values()) for name in zones}
    today, *earlier = [{h: hour for h, hour in hours.items() if hour["clips"] >= 2} for hours in days]
    shares = [(past, shared) for past in earlier
              if (shared := today.keys() & past.keys()) and 2 * len(shared) >= len(today)]
    result = {}
    for name, count in visits.items():
        usual = change = None
        if len(shares) >= 5:
            # Scale each earlier hour to today's footage and keep today's count for the hours it lacks.
            usual = median(count + sum(past[h]["visits"][name] * today[h]["samples"] / past[h]["samples"]
                                       - today[h]["visits"][name] for h in shared) for past, shared in shares)
            # Smaller counts halve or double by chance.
            if max(count, usual) >= 10:
                change = "low" if 2 * count < usual else "high" if count > 2 * usual else None
        result[name] = {"visits": count, "usual": usual, "change": change}
    return {"total": total, "used": used, "compared": len(shares), "zones": result}


def daily(day: date, zones):
    stamp = model_stamp()
    reference = load_view(ZONE_VIEW)
    totals = {name: {"observed_seconds": 0, "visits": 0, "events": [], "no_visit_clips": []} for name in zones}
    clips = []
    total = failed = moved = held = 0
    for captured, path, stat in sorted(recordings(day)):
        total += 1
        cache = cache_path(path, stat, stamp)
        try:
            samples = json.loads(cache.read_text())
        except FileNotFoundError:
            continue
        if samples is None:
            failed += 1
            continue
        # Holdout clips add to the counts, but nothing here may lead to watching or reviewing them.
        hidden = holdout.is_holdout(path.name, holdout.HOLDOUT_CUTOFF, RECORDINGS_DIR)
        if hidden:
            held += 1
        else:
            clips.append({"clip": path.name, "samples": samples})
        if camera_moved(cache, reference):
            moved += 1
            continue
        for name, summary in summarize(samples, zones).items():
            totals[name]["observed_seconds"] += summary["observed_seconds"]
            totals[name]["visits"] += len(summary["visits"])
            if hidden:
                continue
            # A changed recording, detector or rectangle needs a fresh review.
            key = [cache.stem, name, zones[name]]
            recording = {"clip": path.name, "time": captured.strftime("%H:%M:%S")}
            if samples and not summary["visits"]:
                totals[name]["no_visit_clips"].append({
                    **recording, "id": hashlib.sha256(json.dumps(key).encode()).hexdigest(),
                })
            for start, end in summary["visits"]:
                totals[name]["events"].append({
                    **recording, "start": start, "end": end,
                    "id": hashlib.sha256(json.dumps([*key, start, end]).encode()).hexdigest(),
                })
    for zone in totals.values():
        zone["observed_seconds"] = round(zone["observed_seconds"], 1)
    return {"day": day.isoformat(), "available": stamp is not None, "total": total,
            "failed": failed, "moved": moved, "held": held, "clips": clips, "zones": totals}


def index_recordings():
    if not MODEL.is_file():
        return
    CACHE.mkdir(exist_ok=True)
    stamp = MODEL.stat().st_mtime_ns
    files = sorted(recordings(), reverse=True)
    keep = {cache_path(path, stat, stamp) for _, path, stat in files}
    for old in CACHE.glob("?" * 64 + ".*"):
        if old.with_suffix(".json") not in keep:
            old.unlink(missing_ok=True)

    detector = None
    count = 0
    for _, path, stat in files:
        # Uploads go directly to the final filename. Skip files still being written.
        dest = cache_path(path, stat, stamp)
        view = dest.with_suffix(".view")
        if time.time() - stat.st_mtime < 30 or dest.is_file() and view.is_file():
            continue
        if not view.is_file():
            try:
                data = clip_view(path).tobytes()
            except ValueError:
                logging.exception("Cannot read the camera view in %s", path.name)
                data = b""
            replace_bytes(view, data)
        if not dest.is_file():
            if detector is None:
                detector = RabbitDetector(MODEL)
            try:
                samples = analyze(path, detector, {})["samples"]
            except ValueError:
                logging.exception("Cannot analyze %s", path.name)
                samples = None
            replace_bytes(dest, json.dumps(samples, separators=(",", ":")).encode())
        count += 1
        if count == 5:
            break


if __name__ == "__main__":
    index_recordings()
