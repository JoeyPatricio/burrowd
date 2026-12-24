"""Regression gate for the security fixes.

Each check below reproduces a bug that was live on 2026-07-24 and asserts the
fixed behavior. Same shape as test_motion_parity.py: no pytest, plain main(),
exit 1 on failure.

Usage (from server/, runtime venv):
    .venv/Scripts/python.exe -m tests.test_security_regressions

Uses TestClient, which unquotes the URL path into the ASGI scope exactly as
uvicorn does, so the %2e%2e traversal cases reproduce here rather than needing
a live server. Read-only apart from POSTs that touch in-memory state only:
nothing under data/ is written. The one check that logs in successfully
repoints auth.SESSIONS_FILE at a temp directory for its own duration.
"""
import asyncio
import io
import json
import os
import shutil
import sys
import tempfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# These checks must exercise authentication without an owner's .env file.
os.environ["ADMIN_PASSWORD"] = "security-test-password"
os.environ["AGENT_TOKEN"] = "security-test-agent-token"

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from app import auth, rate_limit
from app.config import ADMIN_PASSWORD, AGENT_TOKEN, DATA_DIR
from app.lib import camera_health, heatmaps
from app.main import app
from app.routers import predictions, stream
from app.security import CSP, CSP_HTTPS
from scripts import daily_summary
from tests.checks import check, finish

LAN_PEER = ("192.168.1.50", 50000)
LOOPBACK_PEER = ("127.0.0.1", 50000)


def proxied_client(peer: tuple[str, int]) -> TestClient:
    """The app as uvicorn serves it: ProxyHeadersMiddleware in front, trusting
    only loopback (its default --forwarded-allow-ips), with `peer` as the TCP
    peer address."""
    return TestClient(ProxyHeadersMiddleware(app, trusted_hosts="127.0.0.1"), client=peer)


def test_spa_traversal(client: TestClient) -> None:
    """The SPA fallback served any file on disk."""
    # A known non-secret file two levels up from client/dist, used so the test
    # asserts on content it can name without touching data/.env.
    canary = DATA_DIR.parent / "server" / "requirements.txt"
    canary_text = canary.read_text(encoding="utf-8").strip()

    for path in (
        "/%2e%2e/%2e%2e/server/requirements.txt",
        "/../../server/requirements.txt",
        "/assets/%2e%2e/%2e%2e/%2e%2e/server/requirements.txt",
    ):
        res = client.get(path)
        leaked = canary_text and canary_text in res.text
        check(f"1.1 traversal blocked: {path}", not leaked, f"served {canary} verbatim")

    # The real target: data/.env holds ADMIN_PASSWORD, AGENT_TOKEN, EMAIL_PASS.
    # Assert on marker names only, never on values.
    res = client.get("/%2e%2e/%2e%2e/data/.env")
    exposed = [k for k in ("ADMIN_PASSWORD", "AGENT_TOKEN", "EMAIL_PASS") if k in res.text]
    check("1.1 data/.env not served", not exposed, f"leaked keys {exposed}")

    # The fallback must still work for real assets and unknown SPA routes.
    check("1.1 index still served", client.get("/").status_code == 200)
    check("1.1 unknown route falls back to index", client.get("/highlights").status_code == 200)
    for path in ("/openapi.json", "/docs", "/redoc"):
        check(f"API schema is not public: {path}", client.get(path).text == client.get("/").text)


def test_non_ascii_secrets(client: TestClient) -> None:
    """compare_digest raised TypeError on non-ASCII str."""
    res = client.post("/api/auth/login", json={"password": "pässwörd"})
    # 429 would mean an earlier run tripped the limiter; still not a 500.
    check("1.2 non-ASCII password is 401 not 500", res.status_code in (401, 429), f"got {res.status_code}")

    for body in (b"[]", b"null", b'{"password": "\xff"}', b"{"):
        res = client.post("/api/auth/login", content=body)
        check(f"login body {body!r} is 400", res.status_code == 400, f"got {res.status_code}")
    res = client.post("/api/auth/login", content=b'{"password": "\\ud800"}')
    check("a lone surrogate password is 401 not 500", res.status_code in (401, 429), f"got {res.status_code}")

    # Sent as raw bytes because httpx refuses to ascii-encode a str header
    # value; this is what is actually on the wire. Starlette decodes headers as
    # latin-1, so the route sees a str with codepoints above 127.
    res = client.get("/api/labels", headers={"X-Agent-Token": "tökén".encode("latin-1")})
    check("1.2 non-ASCII agent token is 401 not 500", res.status_code == 401, f"got {res.status_code}")


def test_retired_model_routes(client: TestClient) -> None:
    """Retired model URLs must not serve files or fall back to the dashboard."""
    for path in (
        "/model/model.json",
        "/model/weights.bin",
        "/model/mobilenet/model.json",
        "/model/backups/model.json",
        "/model/%2e%2fbackups/model.json",
        "/model/x%2f%2e%2e%2fbackups/model.json",
        "/model/./backups/model.json",
    ):
        res = client.get(path)
        check(f"1.3 retired model route: {path}", res.status_code == 404, f"got {res.status_code}")


def test_security_headers(client: TestClient) -> None:
    """AdminGuard's 401 short-circuited past the header middleware."""
    res = client.get("/api/labels")
    check("1.4 guarded route is 401", res.status_code == 401, f"got {res.status_code}")
    check("1.4 CSP present on 401", res.headers.get("content-security-policy") == CSP)
    check("1.4 X-Frame-Options present on 401", res.headers.get("x-frame-options") == "DENY")

    res = client.get("/api/health")
    check("1.4 CSP still present on 200", res.headers.get("content-security-policy") == CSP)

    # CORS must not have regressed when the middleware order changed.
    res = client.options(
        "/api/monitor",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    check("1.4 CORS preflight still answered", res.status_code == 200, f"got {res.status_code}")
    check(
        "1.4 CORS preflight allows origin",
        res.headers.get("access-control-allow-origin") == "http://localhost:3000",
    )


def test_private_heatmaps(client: TestClient) -> None:
    """Saved zones and cached detections stay private and independent."""
    zones = "/api/stream/zones"
    day = "/api/stream/heatmap?day=2026-01-02"
    trends = "/api/stream/heatmap/trends?day=2026-01-03"
    review = "/api/stream/heatmap/reviews/{}?day=2026-01-02"
    hdr = {"X-Agent-Token": AGENT_TOKEN}
    check("Require authentication for zones and heatmaps",
          client.get(zones).status_code == client.put(zones, json={}).status_code
          == client.get(day).status_code == client.get(trends).status_code
          == client.put(review.format("unknown")).status_code == 401)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        model = root / "rabbit.onnx"
        model.touch()
        clip = root / "recording-2026-01-02T01-02-03-000Z.webm"
        clip.touch()
        os.utime(clip, (1, 1))
        with (patch.multiple(heatmaps, CACHE=root / "heatmaps", MODEL=model, RECORDINGS_DIR=root,
                             ZONE_VIEW=root / "zones.view",
                             review_store=heatmaps.create_store(root, "visit-reviews.json", {}),
                             zone_store=heatmaps.create_store(root, "zones.json", {})),
              patch.object(heatmaps, "RabbitDetector"), patch.object(heatmaps, "analyze") as analyze,
              patch.object(heatmaps, "clip_view") as clip_view):
            room = np.random.default_rng(0).integers(0, 255, (90, 160), dtype=np.uint8)
            clip_view.return_value = room
            analyze.return_value = {"samples": [[i, [[0, 0, 0.3, 0.3]]] for i in (4, 5, 10, 11)]}
            heatmaps.index_recordings()
            rectangle = {"tray": [0, 0, 0.5, 0.5]}
            client.put(zones, headers=hdr, json=rectangle).raise_for_status()
            bad = client.put(zones, headers=hdr, json={"tray": [1, 1, 0, 0]})
            check("Reject inverted zones without losing saved rectangles",
                  bad.status_code == 422 and client.get(zones, headers=hdr).json() == rectangle)
            tray = client.get(day, headers=hdr).json()["zones"]["tray"]
            url = review.format(tray["events"][0]["id"])
            for event in tray["events"]:
                del event["id"], event["review"]
            check("Link distinct visits to their offsets in the same recording",
                  tray["observed_seconds"] == 0.8 and tray["visits"] == 2 and tray["events"] == [
                      {"clip": clip.name, "time": "01:02:03", "start": 0.8, "end": 1.2},
                      {"clip": clip.name, "time": "01:02:03", "start": 2.0, "end": 2.4},
                  ])
            client.put(url, headers=hdr, json={"review": "false_positive"}).raise_for_status()
            updated = client.get(day, headers=hdr).json()["zones"]["tray"]
            check("Review only one visit without changing counts",
                  [e["review"] for e in updated["events"]] == ["false_positive", None]
                  and updated["visits"] == 2 and updated["observed_seconds"] == 0.8)
            week = client.get(trends + "&periodic=false", headers=hdr).json()
            with patch.object(heatmaps.holdout, "HOLDOUT_CUTOFF", datetime(2026, 1, 2, tzinfo=UTC)):
                held = client.get(day, headers=hdr).json()
                check("Count holdout visits without exposing the clips",
                      held["zones"]["tray"] == {"observed_seconds": 0.8, "visits": 2,
                                                "events": [], "no_visit_clips": []}
                      and held["clips"] == [] and held["held"] == held["total"] == 1
                      and client.get(trends + "&periodic=false", headers=hdr).json() == week
                      and client.put(url, headers=hdr, json={"review": "correct"}).status_code == 409)
            client.put(zones, headers=hdr, json={"tray": [0, 0, 0.6, 0.6]}).raise_for_status()
            check("Reject stale reviews after redrawing a zone",
                  client.put(url, headers=hdr, json={"review": "correct"}).status_code == 409
                  and client.get(day, headers=hdr).json()["zones"]["tray"]["events"][0]["review"] is None)
            periodic = root / "recording-periodic-2026-01-02T02-02-03-000Z.webm"
            periodic.touch()
            os.utime(periodic, (1, 1))
            analyze.return_value = {"samples": [[0, []], [7, []]]}
            heatmaps.index_recordings()
            week = client.get(trends, headers=hdr).json()
            combined = client.get(trends + "&periodic=false", headers=hdr).json()[1]
            check("Distinguish missing footage from empty samples and exclude video gaps",
                  len(week) == 7 and week[0]["sampled_seconds"] == 0
                  and week[1] == {"day": "2026-01-02", "processed": 1, "total": 1,
                                  "sampled_seconds": 0.4, "zones": {"tray": 0}}
                  and combined["sampled_seconds"] == 1.2 and combined["zones"]["tray"] == 0.8)
            tray = client.get(day, headers=hdr).json()["zones"]["tray"]
            [negative] = tray["no_visit_clips"]
            negative_url = review.format(negative["id"])
            check("Offer only clips without visits for missed visit review",
                  negative["clip"] == periodic.name and negative["review"] is None
                  and client.put(negative_url, headers=hdr, json={"review": "correct"}).status_code == 422
                  and client.put(review.format(tray["events"][0]["id"]), headers=hdr,
                                 json={"review": "missed_visit"}).status_code == 422)
            client.put(negative_url, headers=hdr, json={"review": "missed_visit"}).raise_for_status()
            updated = client.get(day, headers=hdr).json()["zones"]["tray"]
            check("Keep missed visit reports separate from detector totals",
                  updated["no_visit_clips"][0]["review"] == "missed_visit"
                  and updated["visits"] == 2 and updated["observed_seconds"] == 0.8)
            heatmaps.save_zone_view(np.roll(room, 5, axis=1))
            shifted = client.get(day, headers=hdr).json()
            check("Pause zone stats but keep detections after the camera moves",
                  shifted["moved"] == len(shifted["clips"]) == 2 and shifted["zones"]["tray"]["visits"] == 0
                  and client.get(trends, headers=hdr).json()[1]["processed"] == 0)
            client.put(zones, headers=hdr, json={}).raise_for_status()
            check("Saving zones offline clears the stored view", heatmaps.load_view(heatmaps.ZONE_VIEW) is None)
            periodic.unlink()
            heatmaps.index_recordings()
            result = client.get(day, headers=hdr).json()
            check("Clear zones without rerunning inference",
                  result["zones"] == {} and len(result["clips"]) == 1 and analyze.call_count == 2)
            clip.unlink()
            heatmaps.index_recordings()
            check("Remove stale samples", not list(heatmaps.CACHE.iterdir()))


def test_visit_routine(client: TestClient) -> None:
    """Zone visits are compared over shared hours, scaled to the footage each day has."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        visit = [[0, [[0, 0, 0.3, 0.3]]], [1, [[0, 0, 0.3, 0.3]]]]

        def save(days_ago, hour, clips, visits, kind="periodic-"):
            for i in range(clips):
                clip = root / f"recording-{kind}2027-01-{15 - days_ago:02}T{hour:02}-{i:02}-00-000Z.webm"
                clip.touch()
                # Three ticks apart leaves a gap in the samples, which ends a visit.
                samples = [[tick + 3 * n, boxes] for n in range(visits) for tick, boxes in visit]
                samples += [[1000 + 3 * n, []] for n in range(20 - len(samples))]
                heatmaps.cache_path(clip, clip.stat(), heatmaps.model_stamp()).write_text(json.dumps(samples))

        model = root / "rabbit.onnx"
        model.touch()
        with patch.multiple(heatmaps, CACHE=root, MODEL=model, RECORDINGS_DIR=root, ZONE_VIEW=root / "zones.view"):
            def routine():
                return heatmaps.visit_routine(date(2027, 1, 15), {"bowl": [0, 0, 0.5, 0.5]})

            save(0, 8, clips=4, visits=1)
            save(0, 9, clips=4, visits=1, kind="clip-")
            for days_ago in range(1, 5):
                save(days_ago, 8, clips=2, visits=5)
            save(5, 8, clips=1, visits=5)
            result = routine()
            check("an hour with one scheduled clip doesn't count toward the five days",
                  result == {"total": 4, "used": 4, "compared": 4,
                             "zones": {"bowl": {"visits": 4, "usual": None, "change": None}}}, str(result))
            save(6, 8, clips=2, visits=5)
            bowl = routine()["zones"]["bowl"]
            check("half the footage counts double",
                  bowl == {"visits": 4, "usual": 20, "change": "low"}, str(bowl))
            for days_ago in (1, 2, 3, 4, 6):
                save(days_ago, 8, clips=2, visits=0)
            bowl = routine()["zones"]["bowl"]
            check("small counts are never called a change",
                  bowl == {"visits": 4, "usual": 0, "change": None}, str(bowl))


def test_stream_frame_limits(client: TestClient) -> None:
    """Bare request.body() with no cap and no type check."""
    if not AGENT_TOKEN:
        check("1.5 stream frame limits", False, "AGENT_TOKEN not set, cannot exercise the route")
        return
    hdr = {"X-Agent-Token": AGENT_TOKEN}

    res = client.post("/api/stream/frame", content=b"not a jpeg", headers={**hdr, "Content-Type": "text/plain"})
    check("1.5 wrong content-type is 415", res.status_code == 415, f"got {res.status_code}")

    oversized = b"\xff\xd8" + b"\x00" * (2 * 1024 * 1024 + 1)
    res = client.post("/api/stream/frame", content=oversized, headers={**hdr, "Content-Type": "image/jpeg"})
    check("1.5 oversized body is 413", res.status_code == 413, f"got {res.status_code}")

    # Frame ingestion and image quality are separate checks.
    res = client.post("/api/stream/frame", content=b"\xff\xd8\xff\xd9", headers={**hdr, "Content-Type": "image/jpeg"})
    check("1.5 frame accepted", res.status_code == 200, f"got {res.status_code}")
    public = client.get("/api/stream/status")
    check("public status hides camera detail", "health" not in public.json())
    check("public cannot reset the reference", client.post("/api/stream/reference").status_code == 401)
    check("private status reports corrupt JPEGs",
          client.get("/api/stream/status", headers=hdr).json()["health"]["issue"] == "unreadable")

    jpeg = io.BytesIO()
    Image.new("L", (640, 360)).save(jpeg, "JPEG")
    with patch.object(stream, "time") as clock:
        start = stream.health.sampled_at + 2
        for seconds, expected in [(0, "low_detail"), (5, "low_detail"), (10, "frozen")]:
            clock.time.return_value = start + seconds
            client.post("/api/stream/frame", content=jpeg.getvalue(), headers={**hdr, "Content-Type": "image/jpeg"})
            status = client.get("/api/stream/status", headers=hdr).json()
            check(f"repeated JPEG at {seconds}s", status["health"]["issue"] == expected)
        clock.time.return_value += 10
        status = client.get("/api/stream/status", headers=hdr).json()
        check("offline status clears health", not status["live"] and "health" not in status)


def test_stale_predictions(client: TestClient) -> None:
    """Repeated labels keep the feed fresh and add up to hourly totals, less any gap."""
    hdr = {"X-Agent-Token": AGENT_TOKEN}
    with tempfile.TemporaryDirectory() as tmp, patch.object(predictions, "ACTIVITY", Path(tmp)), \
            patch.object(predictions, "unsaved", {}), patch.object(predictions, "saved_at", 0.0), \
            patch.object(predictions, "events", []), patch.object(predictions, "time") as clock:
        for seconds, label, count, stale in [
            (0, "resting", 1, False), (25, "resting", 1, False), (50, None, 1, False),
            (56, None, 1, True), (60, "resting", 2, False), (61, "grooming", 3, False),
            (90, "grooming", 3, False),
        ]:
            clock.time.return_value = 1_800_000_000 + seconds
            if label:
                client.post("/api/predictions", json={"label": label, "confidence": 80, "motion": 2},
                            headers=hdr)
            feed = client.get("/api/predictions").json()
            check(f"prediction feed at {seconds}s", (len(feed["events"]), feed["stale"]) == (count, stale))
        saved = json.loads((Path(tmp) / "2027-01-15.json").read_text())
        check("hourly totals skip the gap", saved == {
            "08": {"seconds": 55, "motion": 110, "states": {"resting": 26, "grooming": 29}}}, str(saved))
        for seconds, seen in [(110, 0.25), (130, 0), (151, 1)]:
            clock.time.return_value = 1_800_000_000 + seconds
            client.post("/api/predictions", json={"label": "grooming", "motion": 2, "seen": seen}, headers=hdr)
        saved = json.loads((Path(tmp) / "2027-01-15.json").read_text())["08"]
        check("time without a rabbit is no behavior",
              (saved["seconds"], saved["states"]["grooming"], saved["unseen"]) == (116, 55, 35), str(saved))

    def row():
        return {"seconds": 10, "motion": 20, "states": {"resting": 10}}

    unsaved = {"2027-01-14": {"23": row()}, "2027-01-15": {"08": row()}}
    with tempfile.TemporaryDirectory() as tmp, patch.object(predictions, "ACTIVITY", Path(tmp)), \
            patch.object(predictions, "unsaved", unsaved), patch.object(predictions, "saved_at", 0.0):
        first, second = Path(tmp) / "2027-01-14.json", Path(tmp) / "2027-01-15.json"
        first.write_text("{broken")
        create_store = predictions.create_store

        def store_with_late_row(folder, name, default):
            # Another request adds time while this save is awaited.
            if name == first.name:
                predictions.add_hour(predictions.unsaved.setdefault("2027-01-14", {}), "23", row())
            return create_store(folder, name, default)

        with patch.object(predictions, "create_store", store_with_late_row):
            asyncio.run(predictions.log_activity("resting", 10, 2, None, 1_800_000_000))
        first.unlink()
        asyncio.run(predictions.log_activity("resting", 10, 2, None, 1_800_000_060))
        seconds = [json.loads(path.read_text())[hour]["seconds"] for path, hour in ((first, "23"), (second, "08"))]
        check("a failed save keeps its totals and counts none twice", seconds == [20, 30], str(seconds))


def test_daily_activity(client: TestClient) -> None:
    """A day is compared only with enough earlier days, over the hours both observed well."""
    hdr = {"X-Agent-Token": AGENT_TOKEN}
    url = "/api/predictions/activity?day=2027-01-15"
    check("daily activity is private", client.get(url).status_code == 401)

    def hour(feeding, seconds=3600, **extra):
        return {"seconds": seconds, "motion": 360, "states": {"feeding": feeding}, "unseen": 600, **extra}

    with tempfile.TemporaryDirectory() as tmp, patch.object(predictions, "ACTIVITY", Path(tmp)):
        def save(days_ago, **hours):
            day = date(2027, 1, 15) - timedelta(days=days_ago)
            (Path(tmp) / f"{day}.json").write_text(json.dumps({h[1:]: row for h, row in hours.items()}))

        def verdict():
            body = client.get(url, headers=hdr).json()
            return body["compared"], body["changes"]

        # Hour 10 was barely observed, so today's missing meal there must not count.
        save(0, h08=hour(600), h09=hour(600), h10=hour(0, seconds=600))
        for days_ago in range(1, 5):
            save(days_ago, h08=hour(900), h09=hour(900), h10=hour(3000))
        old = hour(900)
        del old["unseen"]
        save(5, h08=old, h09=old)
        check("four usable days give no verdict", verdict() == (4, None), str(verdict()))
        save(6, h08=hour(900), h09=hour(900))
        check("a third less feeding is no change", verdict() == (5, {}), str(verdict()))
        for days_ago in (1, 2, 3, 4, 6):
            save(days_ago, h08=hour(1500), h09=hour(1500))
        check("under half the usual feeding", verdict() == (5, {"feeding": "low"}), str(verdict()))
        today = client.get(url, headers=hdr).json()["days"][0]
        check("totals leave out the short hour", today == {
            "day": "2027-01-15", "hours": 2, "feeding": 20, "moving": 0, "motion": 0.1,
            "grooming": 0, "unseen": 20}, str(today))

        visits = {"total": 4, "used": 2, "compared": 5, "zones": {
            "bowl_area": {"visits": 7, "usual": 18.2, "change": "low"}, "rug": {"visits": 1, "usual": 3, "change": None}}}
        with (patch.object(daily_summary.heatmaps, "visit_routine", return_value=visits),
              patch.object(daily_summary.heatmaps, "zone_store", predictions.create_store(Path(tmp), "zones.json", {}))):
            subject, text = asyncio.run(daily_summary.summarize(date(2027, 1, 15)))
            learning = asyncio.run(daily_summary.summarize(date(2027, 1, 14)))
            empty = asyncio.run(daily_summary.summarize(date(2027, 2, 15)))
        check("summary email flags low feeding against the usual time",
              subject == "burrowd: feeding lower than usual, bowl area visits lower than usual"
              and "Feeding: 20 min, lower than usual (usually about 50 min)" in text
              and "Not observed: 21 h 50 min" in text
              and "in 2 of 4 scheduled clips:\n  bowl area: 7 (lower than usual, usually about 18)\n"
              "  rug: 1 (usually about 3)\n" in text, subject + text)
        check("summary email gives no verdict without enough usable days",
              learning[0] == "burrowd: bowl area visits lower than usual" and "4 of the 5 earlier days" in learning[1]
              and "Feeding: 50 min\nMoving: 0 min\n" in learning[1] and empty[0] == "burrowd: no activity data"
              and "Feeding" not in empty[1], str((learning, empty)))


def test_camera_outages(client: TestClient) -> None:
    """Camera outages survive a server restart and stay apart from empty footage."""
    hdr = {"X-Agent-Token": AGENT_TOKEN}
    noon = 1_800_014_400  # 2027-01-15 12:00 UTC
    day = "/api/stream/heatmap?day=2027-01-{}"

    def frame(at):
        clock.time.return_value = at
        client.post("/api/stream/frame", content=b"\xff\xd8\xff\xd9",
                    headers={**hdr, "Content-Type": "image/jpeg"}).raise_for_status()
        if camera_health.SEEN.exists():
            os.utime(camera_health.SEEN, (at, at))

    def spans(number):
        body = client.get(day.format(number), headers=hdr).json()
        return body["tracked_from"] and body["tracked_from"][11:19], [[t[8:19] for t in s] for s in body["outages"]]

    with patch.object(stream, "time") as clock:
        clock.time.return_value = noon
        check("no outage claims before tracking starts", spans(15) == (None, []))
        frame(noon)
        frame(noon + 40)
        check("short gaps are not outages", spans(15) == ("12:00:00", []))
        frame(noon + 640)
        check("log a gap in the feed", spans(15)[1] == [["15T12:00:40", "15T12:10:40"]])
        with patch.multiple(stream, latest_at=0, logged_at=None):
            frame(noon + 1240)
            check("log the gap across a server restart", spans(15)[1][1:] == [["15T12:10:40", "15T12:20:40"]])
        stream.latest_at = noon + 1240
        clock.time.return_value = noon + 13 * 3600
        check("split an ongoing outage at midnight",
              spans(15)[1][2:] == [["15T12:20:40", "16T00:00:00"]]
              and spans(16) == ("00:00:00", [["16T00:00:00", "16T01:00:00"]]))


def test_forwarded_for_trust() -> None:
    """Pi review finding 8: any LAN caller could rotate X-Forwarded-For past the login limiter."""
    wrong = {"password": "wrong-password"}
    saved_failures = dict(rate_limit._login_failures)
    rate_limit._login_failures.clear()
    try:
        lan = proxied_client(LAN_PEER)
        codes = [
            lan.post("/api/auth/login", json=wrong, headers={"X-Forwarded-For": f"10.0.0.{i}"}).status_code
            for i in range(12)
        ]
        check("8 untrusted peer's rotating XFF is ignored", codes[:10] == [401] * 10 and codes[10:] == [429, 429],
              str(codes))
        check("8 lockout keyed on the real LAN peer", LAN_PEER[0] in rate_limit._login_failures,
              str(list(rate_limit._login_failures)))

        # The tunnel path: cloudflared on loopback is trusted, so each visitor
        # is limited separately rather than all sharing 127.0.0.1.
        rate_limit._login_failures.clear()
        tunnel = proxied_client(LOOPBACK_PEER)
        codes = [
            tunnel.post("/api/auth/login", json=wrong, headers={"X-Forwarded-For": "203.0.113.7"}).status_code
            for _ in range(11)
        ]
        check("8 trusted proxy's client is locked out", codes[-1] == 429, str(codes))
        res = tunnel.post("/api/auth/login", json=wrong, headers={"X-Forwarded-For": "198.51.100.9"})
        check("8 another tunnel client is not locked out", res.status_code == 401, f"got {res.status_code}")
        check("8 loopback itself is never the limiter key", LOOPBACK_PEER[0] not in rate_limit._login_failures,
              str(list(rate_limit._login_failures)))
    finally:
        rate_limit._login_failures.clear()
        rate_limit._login_failures.update(saved_failures)


def test_https_only_cookie_and_csp() -> None:
    """Pi review finding 8 and CSP note: forwarded scheme trust, and a plain-HTTP LAN dashboard."""
    good = {"password": ADMIN_PASSWORD}
    https = {"X-Forwarded-Proto": "https"}
    saved_sessions = dict(auth._sessions)
    saved_failures = dict(rate_limit._login_failures)
    saved_sessions_file = auth.SESSIONS_FILE
    tmp = Path(tempfile.mkdtemp(prefix="bunnysessions-"))
    # These logins succeed, so they persist: only this test's sessions may
    # reach the file, and the file must be a temp one.
    auth.SESSIONS_FILE = tmp / "sessions.json"
    auth._sessions.clear()
    rate_limit._login_failures.clear()
    try:
        tunnel = proxied_client(LOOPBACK_PEER)
        res = tunnel.post("/api/auth/login", json=good, headers=https)
        check("8 tunnel login succeeds", res.status_code == 200, f"got {res.status_code}")
        check("8 tunnel HTTPS cookie is Secure", "Secure" in res.headers.get("set-cookie", ""),
              res.headers.get("set-cookie", ""))
        check("CSP upgrades subresources over the tunnel",
              res.headers.get("content-security-policy") == CSP_HTTPS)

        lan = proxied_client(LAN_PEER)
        res = lan.post("/api/auth/login", json=good, headers=https)
        check("8 LAN login succeeds", res.status_code == 200, f"got {res.status_code}")
        check("8 spoofed X-Forwarded-Proto from LAN does not mark the cookie Secure",
              "Secure" not in res.headers.get("set-cookie", ""), res.headers.get("set-cookie", ""))

        res = lan.get("/api/health")
        check("plain-HTTP LAN CSP has no upgrade-insecure-requests",
              res.headers.get("content-security-policy") == CSP
              and "upgrade-insecure-requests" not in CSP, res.headers.get("content-security-policy", ""))
        check("other security headers kept on HTTP",
              res.headers.get("x-frame-options") == "DENY"
              and res.headers.get("x-content-type-options") == "nosniff")

        direct = TestClient(app, base_url="https://testserver")
        res = direct.get("/api/health")
        check("CSP upgrades subresources on direct HTTPS",
              res.headers.get("content-security-policy") == CSP_HTTPS)
    finally:
        auth._sessions.clear()
        auth._sessions.update(saved_sessions)
        rate_limit._login_failures.clear()
        rate_limit._login_failures.update(saved_failures)
        auth.SESSIONS_FILE = saved_sessions_file
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    # No `with` block: entering the lifespan would start the label-backup task,
    # which writes to data/backups/. These checks need no startup state.
    client = TestClient(app)
    for fn in (
        test_spa_traversal,
        test_non_ascii_secrets,
        test_retired_model_routes,
        test_security_headers,
        test_camera_outages,
        test_stream_frame_limits,
        test_stale_predictions,
        test_daily_activity,
        test_private_heatmaps,
        test_visit_routine,
    ):
        print(f"\n{fn.__doc__.splitlines()[0]}")
        with (tempfile.TemporaryDirectory() as directory,
              patch.multiple(camera_health, SEEN=Path(directory) / "camera-seen",
                             outage_store=camera_health.create_store(Path(directory), "outages.json", {})),
              patch.multiple(stream, latest_frame=None, latest_at=0, logged_at=None, health=camera_health.CameraHealth())):
            fn(client)

    for fn in (test_forwarded_for_trust, test_https_only_cookie_and_csp):
        print(f"\n{fn.__doc__.splitlines()[0]}")
        fn()

    finish("security regression")


if __name__ == "__main__":
    main()
