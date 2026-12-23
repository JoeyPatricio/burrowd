"""Export the frozen backbone and the trained head to ONNX.

The backbone stays fp32. On the Pi, int8 changed the predicted behavior for 19%
of clips and saved 9 ms of a 1 s frame budget (docs/detector-log.md).

Writes to models/candidate/, never to models/ in place. The agent and the
server read models/*.onnx directly, so exporting in place WAS the deploy, and
that is how a model with `"gate_passed": false` went live. Now an export only
produces a candidate plus candidate/manifest.json (sha256 of every artifact,
git SHA, labels, ethogram version); training/promote.py is the only thing that
moves a candidate into models/, and it refuses unless the gate passed.

Usage (from server/, training venv):
    .venv-train/bin/python -m training.export_onnx [--out DIR] [--detector PATH]
"""
import argparse
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.labels import ETHOGRAM_VERSION, LABELS
from training import crop
from training.artifacts import DETECTOR_NAME, MANIFEST_NAME, artifacts_in, sha256_file
from training.model import EMBEDDING_DIM, build_backbone, load_head

ROOT = Path(__file__).resolve().parent.parent.parent  # burrowd/
LABELS_JSON = ROOT / "data" / "labels.json"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
HEAD_STATE_PATH = MODELS_DIR / "head_state.pt"
CANDIDATE_DIR = MODELS_DIR / "candidate"

# Module globals rather than arguments because tests repoint them (see
# tests/training/test_export_guards.py). set_output_dir() moves both together.
BACKBONE_FP32 = CANDIDATE_DIR / "backbone_fp32.onnx"
HEAD_ONNX = CANDIDATE_DIR / "head.onnx"


def export_backbone(window: int) -> None:
    backbone = build_backbone(pretrained=True)
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        backbone, dummy, str(BACKBONE_FP32),
        input_names=["pixel_values"], output_names=["embedding"],
        dynamic_axes={"pixel_values": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
        dynamo=False,  # see export_head() for why this is pinned
    )
    print(f"Exported {BACKBONE_FP32}")


def export_head(window: int, arm: str) -> None:
    head = load_head(HEAD_STATE_PATH, arm)
    dummy = torch.randn(1, window, EMBEDDING_DIM)
    # dynamo=False pins the legacy TorchScript exporter. torch 2.14 defaults
    # to dynamo=True, which on this model does two unwanted things: it rejects
    # a dynamic `window` axis outright ("tracing inferred a static shape of 8"),
    # and with a batch-1 example input it specializes the batch axis to a
    # literal 1. That is where the deployed head.onnx's static [1, 5] output
    # came from, and a statically-batched head cannot be evaluated in batches.
    # Verified: legacy gives embeddings ['batch','window',1280] -> logits
    # ['batch', len(LABELS)]. tests/test_export_guards.py asserts it.
    torch.onnx.export(
        head, dummy, str(HEAD_ONNX),
        input_names=["embeddings"], output_names=["logits"],
        dynamic_axes={"embeddings": {0: "batch", 1: "window"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported {HEAD_ONNX}")


def set_output_dir(out: Path) -> None:
    global BACKBONE_FP32, HEAD_ONNX
    BACKBONE_FP32 = out / "backbone_fp32.onnx"
    HEAD_ONNX = out / "head.onnx"


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def validate_train_result(result: dict) -> None:
    if result.get("mode") != "all-clips" or not result.get("cv_run_id"):
        raise SystemExit("Export requires a CV-selected all-clips head. Run training.train --all-clips first.")
    if any(key not in result for key in ("cv_arm", "aug_policy", "view", "labels_sha256", "frame_seconds")):
        raise SystemExit("Training result lacks per-arm provenance. Rerun training.train --all-clips.")
    if result.get("ethogram_version") != ETHOGRAM_VERSION:
        raise SystemExit("The head uses a different ethogram. Recode and retrain before export.")
    if result.get("labels_sha256") != sha256_file(LABELS_JSON):
        raise SystemExit("Labels changed after training. Rebuild the cache, cross-validate and retrain before export.")


def check_detector(detector: Path, train_result: dict) -> None:
    if sha256_file(detector) != train_result["crop_params"]["detector_sha256"]:
        raise SystemExit(f"{detector} is not the detector the crop cache was made with. Pass that one as --detector.")


def write_manifest(out: Path, window: int | None = None, train_result: dict | None = None) -> dict:
    manifest = {
        "artifacts": {p.name: sha256_file(p) for p in artifacts_in(out)},
        "git_sha": git_sha(),
        "labels": list(LABELS),
        "ethogram_version": ETHOGRAM_VERSION,
        "window": window,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }
    if train_result is not None:
        manifest.update({key: train_result[key] for key in (
            "cv_arm", "cv_run_id", "labels_sha256", "aug_policy", "view", "frame_seconds",
        )})
        manifest["crop_params"] = train_result.get("crop_params")
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=CANDIDATE_DIR,
                        help="candidate directory (default models/candidate/)")
    parser.add_argument("--detector", type=Path, default=crop.DETECTOR,
                        help="rabbit detector the crop cache was made with, for a crop arm")
    args = parser.parse_args()

    out = args.out.resolve()
    if out == MODELS_DIR.resolve():
        raise SystemExit("Export cannot write into the live models directory. Use models/candidate and promote after evaluation.")
    train_result = json.loads((MODELS_DIR / "train_result.json").read_text())
    validate_train_result(train_result)
    window = train_result["window"]

    out.mkdir(parents=True, exist_ok=True)
    # A stale gate result from an earlier candidate must never be read as
    # applying to this one.
    (out / "gate_result.json").unlink(missing_ok=True)
    set_output_dir(out)
    is_crop = train_result["view"] == "crop"
    if is_crop:
        check_detector(args.detector, train_result)
    # The manifest hashes every graph here, so an earlier candidate's must go.
    for path in artifacts_in(out):
        path.unlink()
    if is_crop:
        shutil.copy2(args.detector, out / DETECTOR_NAME)
    export_backbone(window)
    export_head(window, train_result["cv_arm"])
    manifest = write_manifest(out, window, train_result)
    print(f"\nDone. Candidate in {out} ({len(manifest['artifacts'])} artifacts hashed).")
    print("Nothing is deployed yet: run training.evaluate, then training.promote.")


if __name__ == "__main__":
    main()
