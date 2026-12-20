"""Cache detections outside the server process and apply today's zone definitions on read."""
import hashlib
import json
import logging
import time
from datetime import date, timedelta

from app.config import DATA_DIR, MODELS_ONNX_DIR, RECORDINGS_DIR
from app.lib import holdout
from app.lib.json_store import create_store
from app.lib.recording_name import is_recording_filename
from inference.detector import RabbitDetector
from scripts.zone_visits import FPS, analyze, summarize

MODEL = MODELS_ONNX_DIR / "rabbit.onnx"
CACHE = DATA_DIR / "heatmaps"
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
        if holdout.HOLDOUT_CUTOFF is not None and captured >= holdout.HOLDOUT_CUTOFF:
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


def trends(day: date, zones, periodic: bool):
    stamp = model_stamp()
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
        try:
            samples = json.loads(cache_path(path, stat, stamp).read_text())
        except FileNotFoundError:
            continue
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


def daily(day: date, zones):
    stamp = model_stamp()
    totals = {name: {"observed_seconds": 0, "events": [], "no_visit_clips": []} for name in zones}
    clips = []
    total = failed = 0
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
        clips.append({"clip": path.name, "samples": samples})
        for name, summary in summarize(samples, zones).items():
            totals[name]["observed_seconds"] += summary["observed_seconds"]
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
        zone["visits"] = len(zone["events"])
        zone["observed_seconds"] = round(zone["observed_seconds"], 1)
    return {"day": day.isoformat(), "available": stamp is not None, "total": total,
            "failed": failed, "clips": clips, "zones": totals}


def index_recordings():
    if not MODEL.is_file():
        return
    CACHE.mkdir(exist_ok=True)
    stamp = MODEL.stat().st_mtime_ns
    files = sorted(recordings(), reverse=True)
    keep = {cache_path(path, stat, stamp) for _, path, stat in files}
    for old in CACHE.glob("?" * 64 + ".json"):
        if old not in keep:
            old.unlink(missing_ok=True)

    detector = None
    count = 0
    for _, path, stat in files:
        # Uploads go directly to the final filename. Skip files still being written.
        dest = cache_path(path, stat, stamp)
        if time.time() - stat.st_mtime < 30 or dest.is_file():
            continue
        if detector is None:
            detector = RabbitDetector(MODEL)
        try:
            samples = analyze(path, detector, {})["samples"]
        except ValueError:
            logging.exception("Cannot analyze %s", path.name)
            samples = None
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(samples, separators=(",", ":")))
        tmp.replace(dest)
        count += 1
        if count == 5:
            break


if __name__ == "__main__":
    index_recordings()
