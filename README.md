# burrowd

burrowd is a self-hosted rabbit monitor. Watch a private live stream,
save clips when your rabbit moves, and label behaviors such as grooming or
feeding. You choose which clips appear on the [public demo](https://bunny-tracker.app).

![A rabbit hopping off the couch](docs/demo.gif)

Motion detection works without a trained model. To classify seven behaviors
in real time and enable email alerts, [train and promote a model](docs/pipeline.md)
and restart the camera agent.

## Local setup

Install Node.js, npm, and uv. From the repository root, build the React
dashboard and install the FastAPI server.

```bash
(cd client && npm ci && npm run build)
(cd server && uv sync --frozen --python 3.14 --group dev)
```

For camera capture on Linux, install FFmpeg and the
[agent build dependencies](agent/README.md#build-and-test), then build the
C++ agent. Skip this step for the dashboard alone.

```bash
(cd agent && scripts/fetch-onnxruntime.sh && \
  cmake --preset default && cmake --build --preset default -j2)
```

Create `data/.env` with a dashboard password and a separate agent token.
Generate the token with `python3 -c "import secrets; print(secrets.token_hex(32))"`.
Avoid double quotes and backslashes inside either value.

```ini
ADMIN_PASSWORD="your-password"
AGENT_TOKEN="paste-your-generated-token"

# For camera capture, use the video-index0 path from ls -l /dev/v4l/by-id/
CAMERA_FORMAT=v4l2
CAMERA_INPUT=/dev/v4l/by-id/usb-Your_Camera-video-index0
```

<details>
<summary>Optional camera, storage, and email settings</summary>

To test without a camera, set `CAMERA_FORMAT=lavfi` and
`CAMERA_INPUT=testsrc2=size=640x480:rate=15` in `data/.env`.

The values below are defaults except for the example email credentials.

```ini
# Behavior alerts
# AGENT_INTEREST_THRESHOLD=60        # minimum score for a non-resting behavior (0-100)
# AGENT_MOTION_FLOOR=1               # minimum motion level for an alert
# AGENT_ALERT_STREAK=3               # frames over threshold before an alert

# Clipping Mode, read by the agent at startup
# AGENT_CLIPPING_FRAME_SECONDS=0.5   # motion sampling cadence in Clipping Mode
# AGENT_CLIPPING_SEGMENT_SECONDS=8   # length of a saved clip
# AGENT_CLIPPING_STREAK=1            # frames over threshold to save a clip
# AGENT_CLIPPING_RUN_MODEL=0         # 1 keeps inference on (diagnostic only)

# Initial storage limits. The dashboard saves overrides in data/monitor.json.
# CLIPPING_MAX_UNLABELED=500         # auto-stop at this many unlabeled clips
# CLIPPING_MIN_FREE_GB=10            # auto-stop below this much free disk

# Gmail alerts. Email is off until all three of these are set.
# EMAIL_USER=you@gmail.com
# EMAIL_PASS="your Gmail app password"
# NOTIFY_TO=you@example.com
# NOTIFY_COOLDOWN_MINUTES=10
```

</details>

Run `./run.sh` to start the server and camera agent, or `./run.sh server` for
the dashboard alone. Open [localhost:3001](http://localhost:3001), select
Owner login, and enter your dashboard password.

## Collect and label clips

1. Under Camera, expand Clipping Mode and select Start clipping to collect
   training clips on motion. This pauses behavior predictions and alerts.
   Settings also controls monitoring, email alerts and clipping.
   Use the dry run and motion trace to adjust sensitivity. By default,
   capture stops at 500 unlabeled clips or when free space falls below 10 GB.
2. In Label Studio, press `1` through `7` to [assign a behavior](docs/ethogram.md)
   or `0` for `out_of_view`.
3. In Highlights, watch the recording before selecting Make public and
   confirming with Publish clip. Resting and out-of-view clips stay private.

## Development

Training and Python tests require a separate Python 3.12 environment with
CPU PyTorch. After local setup, run these commands from `server/` in a Git checkout.

```bash
UV_PROJECT_ENVIRONMENT=.venv-train uv sync --frozen --python 3.12 --group train
.venv/bin/python -m pytest -m "not local_data"
.venv/bin/ruff check .
```

See the [capture agent guide](agent/README.md#build-and-test) for C++ tests.

## Further reading

- [Raspberry Pi deployment](deploy/pi/README.md)
- [Research references](docs/references.md)
- [Roadmap](docs/ROADMAP.md)
- [Detector and camera log](docs/detector-log.md)
