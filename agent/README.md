# Capture agent

`burrowd-agent` reads the camera through one ffmpeg process, runs motion
detection and the promoted ONNX model on sampled frames, and sends the live
view, predictions, clips, and alerts to the server. It reads `data/.env` and
`server/models/`. Linux only (`CAMERA_FORMAT` is `v4l2` or `lavfi`).

| Module | Does |
|---|---|
| `src/motion` | Pixel-diff motion level, hot cells, and lighting changes |
| `src/crop` | The rabbit crop from `server/training/crop.py`, bit-exact with Pillow and OpenCV |
| `src/inference` | Frame normalization, ONNX backbone, temporal head and rabbit detector, `promoted.json` checks |
| `src/decision` | Alerts, motion capture, periodic sampling and Clipping Mode |
| `src/ffmpeg` | ffmpeg arguments and lifecycle, raw frames, and the MJPEG live view on fd 3 |
| `src/server` | HTTP client, uploads, the pending-clip queue, and segment pruning |
| `src/main.cpp` | Configuration, the monitor state machine, threads, and signals |

The fixtures in `tests/fixtures/` have no generator. Edit them by hand when
behavior changes on purpose. The inference fixture uses `backbone_fp32.onnx`
because int8 output varies across x86 CPUs.

## Collect quiet periods

Set `AGENT_PERIODIC_SECONDS=900` in `data/.env` and restart the agent to
sample every 15 minutes in normal mode. The default is `0` (off). The first
interval starts with the first frame. Clipping Mode suspends the timer.
Periodic samples leave the motion and alert cooldown unchanged.

Motion and periodic capture queue the segment being written and upload it
once ffmpeg opens the next segment. Multiple triggers in one segment produce
one queued clip. The server names periodic samples `recording-periodic-*.webm`
and applies the same free-disk floor as motion clips. Update the server
before enabling periodic sampling.

## Build and test

Packages: `cmake g++ libssl-dev nlohmann-json3-dev catch2 unzip` on Debian
(`cmake nlohmann-json catch2 unzip` on Arch).

```bash
cd agent
scripts/fetch-onnxruntime.sh          # ONNX Runtime 1.29.0 into ~/.cache/burrowd/
cmake --preset default && cmake --build --preset default -j && ctest --preset default
```

The `asan` and `tsan` presets build into `build-asan/` and `build-tsan/`, and
CI runs all three. Run `clang-format -i` on changed files. The binary locates
the repo from its own path, so keep it inside the checkout.

## Latency

Each frame log line carries `t=<ms>`, from a whole raw frame to the decision.
Without a promoted model that's motion alone.

```bash
journalctl -u burrowd-agent --since "1 hour ago" | agent/scripts/latency_summary.sh
```
