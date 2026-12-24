"""Port of server/routes/predictions.js."""
import time
from datetime import date, timedelta
from statistics import median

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
    ACTIVITY.mkdir(exist_ok=True)
    pending, unsaved = unsaved, {}
    for day, hours in pending.items():
        def merge(saved, hours=hours):
            for hour, row in hours.items():
                add_hour(saved, hour, row)
            return saved
        try:
            await create_store(ACTIVITY, f"{day}.json", {}).update(merge)
        except Exception as err:
            # Put the day back for the next save, beside anything added meanwhile.
            print(f"predictions: could not save activity for {day}, will retry: {err}")
            merge(unsaved.setdefault(day, {}))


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


def usable_hours(day: dict) -> dict:
    """Hours observed long enough to compare. Those without `unseen` count empty frames as behavior."""
    return {hour: row for hour, row in day.items() if "unseen" in row and row["seconds"] >= 45 * 60}


def measure(rows: list[dict]) -> dict:
    def minutes(*labels):
        return round(sum(row["states"].get(label, 0) for row in rows for label in labels) / 60, 1)

    seconds = sum(row["seconds"] for row in rows)
    return {"feeding": minutes("feeding"),
            "moving": minutes("locomotion", "locomotion_rapid"),  # mostly confused with each other
            "motion": round(sum(row["motion"] for row in rows) / seconds, 3) if seconds else 0}


def compare(today: dict, earlier: list[dict]) -> tuple[int, dict | None, dict | None]:
    """How many earlier days could be compared, what is under half or over double the usual, and the usual minutes.

    Each day is compared over the hours it shares with today. Days sharing under half
    of today's hours are skipped, and with fewer than five left there is no verdict.
    Being the lowest of eight days isn't enough, since one normal day in eight is.
    """
    pairs = []
    for day in earlier:
        shared = today.keys() & day.keys()
        if shared and 2 * len(shared) >= len(today):
            pairs.append((measure([today[h] for h in shared]), measure([day[h] for h in shared])))
    if len(pairs) < 5:
        return len(pairs), None, None
    changes = {}
    for name in ("feeding", "moving", "motion"):
        if median(2 * now[name] - then[name] for now, then in pairs) < 0:
            changes[name] = "low"
        elif median(now[name] - 2 * then[name] for now, then in pairs) > 0:
            changes[name] = "high"
    # An earlier day takes today's minutes for the hours it lacks, so both cover the same hours.
    whole = measure(list(today.values()))
    usual = {name: round(median(then[name] + whole[name] - now[name] for now, then in pairs), 1)
             for name in ("feeding", "moving")}
    return len(pairs), changes, usual


async def daily_routine(day: date) -> dict:
    """The day's totals beside the seven days before it."""
    days = [day - timedelta(days=i) for i in range(min(8, day.toordinal()))]
    logs = [await create_store(ACTIVITY, f"{d}.json", {}).read() for d in days]
    hours = [usable_hours(log) for log in logs]
    compared, changes, usual = compare(hours[0], hours[1:])
    rows = [{"day": d.isoformat(), "hours": len(usable), **measure(list(usable.values())),
             "grooming": round(sum(row["states"].get("grooming", 0) for row in usable.values()) / 60, 1),
             "unseen": round(sum(row["unseen"] for row in usable.values()) / 60, 1)}
            for d, usable in zip(days, hours, strict=True)]
    return {"days": rows, "compared": compared, "changes": changes, "usual": usual}


@router.get("/activity")
async def get_activity(day: date):
    """Private: see daily_routine."""
    return JSONResponse(await daily_routine(day), headers={"Cache-Control": "no-store"})


@router.get("")
@router.get("/")
@public_limiter.limit("120/minute")
async def get_predictions(request: Request):
    """Public: text-only live feed (no video involved). Rate-limited (120/min,
    matches express-rate-limit's windowMs 60s max 120) so bots can't DoS it."""
    return {"events": events, "stale": bool(events) and time.time() - seen_at > STALE_SECONDS}
