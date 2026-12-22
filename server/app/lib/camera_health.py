"""Checks on the private camera feed and a log of its outages."""
from datetime import UTC, date, datetime, timedelta
from io import BytesIO

import numpy as np
from PIL import Image

from app.config import DATA_DIR
from app.lib.iso_time import to_iso_millis
from app.lib.json_store import create_store

VIEW_SHAPE = (90, 160)
OUTAGE_SECONDS = 60
outage_store = create_store(DATA_DIR, "outages.json", {})
# The modification time is the last known frame, so outages survive a server restart.
SEEN = DATA_DIR / "camera-seen"


def last_seen() -> float | None:
    try:
        return SEEN.stat().st_mtime
    except FileNotFoundError:
        return None


async def log_frame(previous: float | None, now: float) -> None:
    """Record the gap since the previous frame if the feed was down."""
    def save(log):
        log.setdefault("since", now)
        if previous is not None and now - previous >= OUTAGE_SECONDS:
            log.setdefault("outages", []).append([previous, now])
        return log

    if previous is None or now - previous >= OUTAGE_SECONDS:
        await outage_store.update(save)
    SEEN.touch()


def outages_on(day: date, log: dict, last: float | None, now: float) -> dict:
    """Outages clipped to one UTC day. The current one has no saved end yet."""
    midnight = datetime(day.year, day.month, day.day, tzinfo=UTC)
    start, end = midnight.timestamp(), (midnight + timedelta(days=1)).timestamp()
    since = log.get("since")
    if since is None or since >= end:
        return {"tracked_from": None, "outages": []}
    spans = log.get("outages", [])
    if last is not None and now - last >= OUTAGE_SECONDS:
        spans = [*spans, [last, now]]
    return {
        "tracked_from": to_iso_millis(max(since, start)),
        "outages": [[to_iso_millis(max(a, start)), to_iso_millis(min(b, end))]
                    for a, b in spans if a < end and b > start],
    }


def frame_view(jpeg: bytes) -> np.ndarray | None:
    try:
        with Image.open(BytesIO(jpeg), formats=["JPEG"]) as frame:
            if frame.width * frame.height > 4096 * 2160:
                return None
            return view_of(frame)
    except (OSError, Image.DecompressionBombError):
        return None


def view_of(frame: Image.Image) -> np.ndarray:
    return np.asarray(frame.convert("L").resize(VIEW_SHAPE[::-1]))


def view_edges(view: np.ndarray) -> np.ndarray:
    gray = view.astype(np.float32)
    return np.maximum(abs(np.diff(gray, axis=1))[:-1], abs(np.diff(gray, axis=0))[:, :-1])


def view_moved(reference: np.ndarray, view: np.ndarray) -> bool:
    # Infrared haze lowers edge correlation as much as a real shift does, but
    # the best alignment stays put. Two cells are 8 pixels in a 640 x 360 frame.
    a, b = (edges - edges.mean() for edges in (view_edges(reference), view_edges(view)))
    match = np.fft.irfft2(np.fft.rfft2(b) * np.conj(np.fft.rfft2(a)), s=a.shape)
    offset = np.unravel_index(match.argmax(), a.shape)
    return max(min(i, size - i) for i, size in zip(offset, a.shape, strict=True)) >= 2


class CameraHealth:
    def __init__(self):
        self.detail = None
        self.sampled_at = None
        self.changed_at = None
        self.reset_reference()

    def reset_reference(self):
        self.reference = None
        self.mismatches = 0
        self.issue = "checking"

    def observe(self, edges: np.ndarray | None):
        if edges is None:
            self.detail = None
            self.issue = "unreadable"
            self.mismatches = 0
            return
        self.detail = round(float(edges.mean()), 1)
        if self.detail < 5:
            self.issue = "low_detail"
            self.mismatches = 0
            return
        # Compare edge positions so a day/night exposure change alone is harmless.
        pattern = edges / np.linalg.norm(edges)
        if self.reference is None and self.detail >= 10:
            self.reference = pattern
        if self.reference is not None and (pattern * self.reference).sum() < 0.65:
            self.mismatches += 1
        else:
            self.mismatches = 0
        self.issue = "view_changed" if self.mismatches >= 3 else None

    def status(self, now: float):
        frozen = self.changed_at is not None and now - self.changed_at >= 10
        return {"issue": "frozen" if frozen else self.issue, "detail": self.detail}
