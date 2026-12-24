"""Port of server/routes/predictions.js."""
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config import DATA_DIR
from app.lib.iso_time import to_iso_millis
from app.lib.json_store import create_store
from app.rate_limit import public_limiter

router = APIRouter()

# In-memory ring buffer of recent predictions for the public demo feed. Empty
# on boot, same as the Node version — nothing here outlives a restart.
MAX_EVENTS = 50
events: list[dict] = []

# The agent repeats its current label every 10 seconds.
STALE_SECONDS = 30
seen_at = 0.0

# Hourly totals outlive the clips. They are saved once a minute to spare the SD card.
ACTIVITY = DATA_DIR / "activity"
SAVE_SECONDS = 60
unsaved: dict[str, dict[str, dict]] = {}
saved_at = 0.0


class PredictionBody(BaseModel):
    label: str | None = None
    confidence: float | None = None
    motion: float | None = None  # mean level since the previous report
    seen: float | None = Field(None, ge=0, le=1)  # share of those frames cropped around a rabbit


def add_hour(day: dict, hour: str, row: dict) -> None:
    total = day.setdefault(hour, {"seconds": 0, "motion": 0, "states": {}})
    total["seconds"] = round(total["seconds"] + row["seconds"], 1)
    total["motion"] = round(total["motion"] + row["motion"], 1)
    for label, seconds in row["states"].items():
        total["states"][label] = round(total["states"].get(label, 0) + seconds, 1)
    if "unseen" in row:
        total["unseen"] = round(total.get("unseen", 0) + row["unseen"], 1)


async def log_activity(label: str, seconds: float, motion: float, seen: float | None, now: float) -> None:
    """Add time in one state to its UTC hour. Divide motion by seconds for the hour's mean."""
    global unsaved, saved_at
    day, hour = to_iso_millis(now)[:13].split("T")
    row = {"seconds": seconds, "motion": motion * seconds, "states": {label: seconds}}
    if seen is not None:
        # The model names a state even for an empty room, so keep that time out of the states.
        row["states"] = {label: seconds * seen} if seen else {}
        row["unseen"] = seconds * (1 - seen)
    add_hour(unsaved.setdefault(day, {}), hour, row)
    if now - saved_at < SAVE_SECONDS:
        return
    saved_at = now
    pending, unsaved = unsaved, {}
    ACTIVITY.mkdir(exist_ok=True)
    for day, hours in pending.items():
        def merge(saved, hours=hours):
            for hour, row in hours.items():
                add_hour(saved, hour, row)
            return saved
        await create_store(ACTIVITY, f"{day}.json", {}).update(merge)


@router.post("")
@router.post("/")
async def post_prediction(body: PredictionBody):
    """The agent reports a new label or repeats the current one — AGENT_TOKEN-guarded."""
    global seen_at
    if not body.label:
        return JSONResponse(status_code=400, content={"error": "label required"})
    now = time.time()
    # The previous label held until this report.
    held = (events[-1]["label"], now - seen_at) if events and now - seen_at <= STALE_SECONDS else None
    # The same label after a gap is a new observation, so it gets its own event.
    if not events or events[-1]["label"] != body.label or now - seen_at > STALE_SECONDS:
        events.append({"label": body.label, "confidence": body.confidence, "time": to_iso_millis(now)})
    seen_at = now
    while len(events) > MAX_EVENTS:
        events.pop(0)
    if held and body.motion is not None:
        await log_activity(*held, body.motion, body.seen, now)
    return {"ok": True}


@router.get("")
@router.get("/")
@public_limiter.limit("120/minute")
async def get_predictions(request: Request):
    """Public: text-only live feed (no video involved). Rate-limited (120/min,
    matches express-rate-limit's windowMs 60s max 120) so bots can't DoS it."""
    return {"events": events, "stale": bool(events) and time.time() - seen_at > STALE_SECONDS}
