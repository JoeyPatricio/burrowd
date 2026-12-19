"""In-memory checks on the private camera feed."""
from io import BytesIO

import numpy as np
from PIL import Image


def frame_edges(jpeg: bytes) -> np.ndarray | None:
    try:
        with Image.open(BytesIO(jpeg), formats=["JPEG"]) as frame:
            if frame.width * frame.height > 4096 * 2160:
                return None
            gray = np.asarray(frame.convert("L").resize((160, 90)), dtype=np.float32)
    except (OSError, Image.DecompressionBombError):
        return None
    return np.maximum(abs(np.diff(gray, axis=1))[:-1], abs(np.diff(gray, axis=0))[:, :-1])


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
