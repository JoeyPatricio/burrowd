# Working on burrowd

Start with "Resume here" in [docs/ROADMAP.md](docs/ROADMAP.md) for current state
and open work. Dated measurements go in [docs/detector-log.md](docs/detector-log.md).

## Layout

- `agent/`: C++ capture agent. Motion, rabbit crop, ONNX inference, alerts.
- `server/app/`: FastAPI server.
- `server/training/`: training, evaluation and promotion. Follow the step order in [docs/pipeline.md](docs/pipeline.md).
- `client/`: React dashboard, built with Vite.
- `deploy/pi/`: systemd units and the Pi install guide.

## Holdout

Clips captured on or after `HOLDOUT_CUTOFF` are reserved for one final
evaluation. The Pi's cutoff is in the roadmap.

- Never use holdout clips or `data/labels.holdout.json` for training, tuning, calibration or detector comparisons.
- Zone visit counts may include holdout clips. Don't show those clips for review or use their counts to tune or choose a detector.
- Check the Pi's cutoff before sampling footage. A local copy may have none set.
- Use `server/app/lib/holdout.py` to decide whether a clip is held out.

## Python environments

Run Python commands from `server/`.

- `.venv` (3.14, no torch) runs the server, tests, `training.promote` and `training.calibrate_gate`.
- `.venv-train` (3.12, CPU torch) runs the rest of `training/`. The test suite needs it too.

Don't import torch in `app/`, `inference/` or `shared/`. After a dependency
change, run `uv lock` and regenerate both requirements files with the commands
in [docs/pipeline.md](docs/pipeline.md#the-two-venv-rule).

## Checks

Server and training, from `server/`:

```bash
.venv/bin/python -m pytest -m "not local_data"
.venv/bin/ruff check .
```

Pytest collects only `tests/test_scripts.py`, which runs the other test files
as scripts. Some tests need `client/dist`, so build the client first. Don't run
`ruff format`.

Agent, from `agent/`:

```bash
cmake --preset default && cmake --build --preset default -j && ctest --preset default
clang-format --dry-run -Werror src/*.cpp src/*.hpp tests/*.cpp tests/*.hpp
```

Repeat the first line with `asan` and `tsan` after changing threads, process
handling or buffers. For the client, run `npm run build` from `client/`.

## Code that must stay in step

- `agent/src/crop.cpp` matches `server/training/crop.py` bit for bit. The crop uses only past frames.
- `agent/src/motion.cpp` matches `server/shared/motion.py`.
- `agent/tests/fixtures/` has no generator. Edit a fixture only when behavior changes on purpose.
- A crop model depends on the `rabbit.onnx` it was trained with. Retrain instead of swapping the detector.

## The live Pi

The Pi records real footage around the clock. Read-only checks are fine. Get
the owner's approval before restarting services, deploying, changing its env
file or data, or promoting a model there.

## Private files

This repo is public. Keep `data/.env`, recordings, current labels, embeddings,
`rabbit.onnx` and `notes/` out of Git.
