"""Port of server/routes/stream.js."""
import asyncio
import logging
import time
from datetime import date
from typing import Literal

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse, StreamingResponse
from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors

from app.auth import is_authed
from app.config import MODELS_ONNX_DIR
from app.lib import camera_health, heatmaps
from app.lib.camera_health import CameraHealth, frame_view, view_edges
from app.rate_limit import public_limiter
from inference.detector import RabbitDetector
from scripts.zone_visits import validate_zones

router = APIRouter()

# Latest frame pushed by the camera agent (module-level, matches the Node
# route's in-process globals — reset on restart, single-process only).
latest_frame: bytes | None = None
latest_at: float = 0
health = CameraHealth()
logged_at: float | None = None
DETECTOR_PATH = MODELS_ONNX_DIR / "rabbit.onnx"
detector: RabbitDetector | None = None
detector_failed = False
preview_lock = asyncio.Lock()
preview_at = 0.0
preview_frame = b""


async def get_detector() -> RabbitDetector | None:
    global detector, detector_failed
    async with preview_lock:
        if detector is None and not detector_failed:
            try:
                detector = await asyncio.to_thread(RabbitDetector, DETECTOR_PATH)
            except (ValueError, OSError, ort_errors.Fail, ort_errors.InvalidGraph,
                    ort_errors.InvalidProtobuf, ort_errors.NoSuchFile, ort_errors.RuntimeException,
                    ort_errors.NotImplemented, ort_errors.InvalidArgument):
                logging.exception("Rabbit preview disabled until server restart")
                detector_failed = True
        return detector


async def annotated_preview(model: RabbitDetector) -> tuple[float, bytes]:
    """Share one annotated frame across simultaneous private viewers."""
    global preview_at, preview_frame
    async with preview_lock:
        if latest_at - preview_at >= 0.2:
            at, frame = latest_at, latest_frame
            try:
                preview_frame = await asyncio.to_thread(model.annotate, frame)
            except OSError as err:
                logging.warning("Skipping unreadable preview frame: %s", err)
                return preview_at, preview_frame
            preview_at = at
        return preview_at, preview_frame

# Restores the limits the Node route had as express.raw({ type: 'image/jpeg',
# limit: '2mb' }). Whatever lands here is held in process memory until the next
# frame replaces it and is served back to the dashboard labeled image/jpeg, so
# an unbounded body from a wedged agent is worth rejecting even though this
# route already requires the agent token.
MAX_FRAME_BYTES = 2 * 1024 * 1024


@router.post("/frame")
async def push_frame(request: Request):
    """Agent pushes a JPEG (AGENT_TOKEN-guarded, same as index.js's adminGuard
    on this prefix — is_authed() accepts the agent token)."""
    global latest_frame, latest_at, logged_at
    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if content_type != "image/jpeg":
        return JSONResponse(status_code=415, content={"error": "Expected image/jpeg"})
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_FRAME_BYTES:
        return JSONResponse(status_code=413, content={"error": "Frame too large"})
    body = await request.body()
    # Re-check after reading: content-length is absent on a chunked upload.
    if len(body) > MAX_FRAME_BYTES:
        return JSONResponse(status_code=413, content={"error": "Frame too large"})
    now = time.time()
    if body != latest_frame or now - latest_at >= 10:
        health.changed_at = now
    previous = latest_at or camera_health.last_seen()
    latest_frame = body
    latest_at = now
    if logged_at is None or now - logged_at >= 30:
        logged_at = now
        await camera_health.log_frame(previous, now)
    if health.sampled_at is None or now - health.sampled_at >= 1:
        health.sampled_at = now
        view = await asyncio.to_thread(frame_view, body)
        if health.sampled_at == now:
            health.observe(None if view is None else view_edges(view))
    return {"ok": True}


@router.get("/status")
@public_limiter.limit("120/minute")
async def stream_status(request: Request):
    """Public: is the agent streaming right now? Rate-limited (120/min)."""
    now = time.time()
    live = bool(latest_frame) and now - latest_at < 10
    private = is_authed(request)
    result = {"live": live, "detector": private and not detector_failed and DETECTOR_PATH.is_file()}
    if private and live:
        result["health"] = health.status(now)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@router.post("/reference")
async def reset_reference():
    health.reset_reference()
    return {"ok": True}


@router.get("/zones")
async def get_zones():
    return await heatmaps.zone_store.read()


@router.put("/zones")
async def save_zones(zones: dict):
    try:
        validate_zones(zones)
    except ValueError as err:
        return JSONResponse(status_code=422, content={"error": str(err)})
    live = latest_frame is not None and time.time() - latest_at < 10
    await asyncio.to_thread(heatmaps.save_zone_view, frame_view(latest_frame) if live else None)
    return await heatmaps.zone_store.update(lambda _: zones)


@router.get("/heatmap")
async def heatmap(day: date):
    zones = await heatmaps.zone_store.read()
    result = await asyncio.to_thread(heatmaps.daily, day, zones)
    reviews = await heatmaps.review_store.read()
    for zone in result["zones"].values():
        for event in zone["events"] + zone["no_visit_clips"]:
            event["review"] = reviews.get(event["id"], {}).get("review")
    outages = await camera_health.outage_store.read()
    result.update(camera_health.outages_on(day, outages, latest_at or camera_health.last_seen(), time.time()))
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@router.get("/heatmap/trends")
async def heatmap_trends(day: date, periodic: bool = True):
    zones = await heatmaps.zone_store.read()
    rows = await asyncio.to_thread(heatmaps.trends, day, zones, periodic)
    return JSONResponse(rows, headers={"Cache-Control": "no-store"})


@router.put("/heatmap/reviews/{event_id}")
async def review_visit(event_id: str, day: date,
                       review: Literal["correct", "false_positive", "no_visit", "missed_visit",
                                       "uncertain", "unreviewed"] = Body(embed=True)):
    zones = await heatmaps.zone_store.read()
    result = await asyncio.to_thread(heatmaps.daily, day, zones)
    match = next(((name, event) for name, zone in result["zones"].items()
                  for event in zone["events"] + zone["no_visit_clips"] if event["id"] == event_id), None)
    if match is None:
        return JSONResponse(status_code=409, content={"error": "Visit changed. Refresh the heatmap."})
    name, event = match
    outcomes = ("correct", "false_positive") if "start" in event else ("no_visit", "missed_visit")
    if review not in (*outcomes, "uncertain", "unreviewed"):
        return JSONResponse(status_code=422, content={"error": "Invalid review for this recording."})

    def save(reviews):
        if review == "unreviewed":
            reviews.pop(event_id, None)
        else:
            reviews[event_id] = {**event, "zone": name, "rectangle": zones[name], "review": review}
        return reviews

    await heatmaps.review_store.update(save)
    return {"review": None if review == "unreviewed" else review}


@router.get("/live")
async def stream_live(request: Request, boxes: bool = False):
    """PRIVATE: requires admin login. MJPEG multipart stream, ~12fps to match
    the agent's stream output cadence."""
    if not is_authed(request):
        return JSONResponse(status_code=401, content={"error": "Login required. The live stream is private."})
    model = await get_detector() if boxes and DETECTOR_PATH.is_file() else None
    if boxes and model is None:
        return JSONResponse(status_code=503, content={"error": "Rabbit detector unavailable"})

    async def frame_generator():
        last_sent = 0.0
        try:
            while True:
                await asyncio.sleep(0.08)  # ~12 fps
                if await request.is_disconnected():
                    break
                if not latest_frame or latest_at == last_sent:
                    continue
                at, frame = await annotated_preview(model) if model else (latest_at, latest_frame)
                if at == last_sent:
                    continue
                last_sent = at
                yield (
                    b"--bunnyframe\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                    + frame + b"\r\n"
                )
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=bunnyframe",
        headers={"Cache-Control": "no-cache, no-store", "Pragma": "no-cache"},
    )
