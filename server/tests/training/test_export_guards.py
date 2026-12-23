"""Regression gate for the export guards.

Three things that were silently wrong and would each ship a broken model:
  0.1 head.onnx exported with a STATIC batch axis, so the head could not be
      evaluated in batches. torch 2.14 defaults to the dynamo exporter, which
      specializes a batch-1 example input to a literal 1 and rejects the
      dynamic window axis outright.
  0.2 export_head used strict load_state_dict; that must STAY strict, because
      strict=False would "succeed" against a stale checkpoint by leaving the
      final layer at its random init and export a model that predicts noise.
  0.3 training/model.py hardcoded NUM_CLASSES = 5, which survived the ethogram
      v2 migration.

Nothing here writes into models/ or touches data/labels.json. No trained
checkpoint is required.

Usage (from server/, training venv):
    .venv-train/bin/python -m tests.training.test_train_guards
    .venv-train/bin/python -m tests.training.test_export_guards
"""
import json
import sys
import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

warnings.filterwarnings("ignore")

import onnx
import torch

from shared.labels import ALL_CODES, CODING_ONLY, LABELS
from tests.checks import check, finish
from training import export_onnx
from training.artifacts import sha256_file
from training.model import EMBEDDING_DIM, HEADS, NUM_CLASSES, TemporalHead


def _onnx_shape(value_info) -> list:
    return [d.dim_param or d.dim_value for d in value_info.type.tensor_type.shape.dim]


def test_head_exports_with_dynamic_batch_axis() -> None:
    """0.1: head.onnx must keep batch and window dynamic."""
    for arm in HEADS:
        _check_dynamic_batch_axis(arm)


def _check_dynamic_batch_axis(arm: str) -> None:
    head = HEADS[arm]()
    out = Path(tempfile.mkdtemp()) / "head.onnx"
    export_onnx.HEAD_ONNX, real = out, export_onnx.HEAD_ONNX
    try:
        # Call the real exporter, not a copy of its arguments, so this test
        # fails if someone drops dynamo=False or edits the dynamic_axes.
        torch.save(head.state_dict(), state := Path(tempfile.mkdtemp()) / "head_state.pt")
        export_onnx.HEAD_STATE_PATH, real_state = state, export_onnx.HEAD_STATE_PATH
        try:
            export_onnx.export_head(window=8, arm=arm)
        finally:
            export_onnx.HEAD_STATE_PATH = real_state
    finally:
        export_onnx.HEAD_ONNX = real

    model = onnx.load(str(out))
    got_in = _onnx_shape(model.graph.input[0])
    got_out = _onnx_shape(model.graph.output[0])
    check(f"0.1 {arm} embeddings input keeps batch and window dynamic",
          got_in == ["batch", "window", EMBEDDING_DIM], f"got {got_in}")
    check(f"0.1 {arm} logits output has a dynamic batch axis",
          got_out[0] == "batch", f"got {got_out}")
    check(f"0.1 {arm} logits width matches the ethogram",
          got_out[-1] == len(LABELS), f"got {got_out[-1]}, ethogram has {len(LABELS)}")


def test_head_export_rejects_a_stale_checkpoint() -> None:
    """0.2: a checkpoint with the wrong class count must raise, not load."""
    stale = TemporalHead(num_classes=len(LABELS) - 1)
    state = Path(tempfile.mkdtemp()) / "stale.pt"
    torch.save(stale.state_dict(), state)

    export_onnx.HEAD_STATE_PATH, real = state, export_onnx.HEAD_STATE_PATH
    try:
        export_onnx.export_head(window=8, arm="gru")
        check("0.2 a stale checkpoint raises instead of exporting", False,
              "export_head accepted a head with the wrong class count")
    except RuntimeError as err:
        check("0.2 a stale checkpoint raises instead of exporting",
              "size mismatch" in str(err).lower() or "shape" in str(err).lower(),
              f"raised but not about shape: {err}")
    except Exception as err:  # noqa: BLE001 - any other failure is still a failure
        check("0.2 a stale checkpoint raises instead of exporting", False,
              f"raised {type(err).__name__}: {err}")
    finally:
        export_onnx.HEAD_STATE_PATH = real


def test_class_count_is_derived_from_the_ethogram() -> None:
    """0.3: no hardcoded class count anywhere in the model definition."""
    check("0.3 model.NUM_CLASSES tracks the ethogram",
          NUM_CLASSES == len(LABELS), f"{NUM_CLASSES} vs {len(LABELS)}")
    check("0.3 a default-constructed head is the ethogram's width",
          TemporalHead().fc.out_features == len(LABELS),
          f"{TemporalHead().fc.out_features} vs {len(LABELS)}")
    check("0.3 out_of_view is a valid code but not a model class",
          set(ALL_CODES) - set(LABELS) == set(CODING_ONLY),
          f"ALL_CODES={ALL_CODES} LABELS={LABELS}")


def test_export_requires_matching_training() -> None:
    """Export cannot use a head predating current labels, or another detector than the crop's."""
    with tempfile.TemporaryDirectory(prefix="bunnyexport-") as tmp:
        labels = Path(tmp) / "labels.json"
        labels.write_text(json.dumps({"a.webm": LABELS[0]}))
        result = {"mode": "all-clips", "cv_run_id": "test-run", "cv_arm": "gru@albu_v1",
                  "aug_policy": "albu_v1", "view": "full", "frame_seconds": 1.0, "labels_sha256": sha256_file(labels),
                  "ethogram_version": export_onnx.ETHOGRAM_VERSION}
        with patch.object(export_onnx, "LABELS_JSON", labels):
            export_onnx.validate_train_result(result)
            check("CV-selected training is exportable", True)
            for name, changed in (
                ("legacy selection", {"mode": "legacy-split"}),
                ("changed labels", {"labels_sha256": "0" * 64}),
                ("old ethogram", {"ethogram_version": "1.0"}),
            ):
                try:
                    export_onnx.validate_train_result({**result, **changed})
                    check(f"export refuses {name}", False)
                except SystemExit:
                    check(f"export refuses {name}", True)
        detector = Path(tmp) / "other.onnx"
        detector.write_bytes(b"another detector")
        try:
            export_onnx.check_detector(detector, {"crop_params": {"detector_sha256": "0" * 64}})
            check("export refuses a detector the crop cache did not use", False)
        except SystemExit as err:
            check("export refuses a detector the crop cache did not use", "--detector" in str(err))
        detector.unlink()
        manifest = export_onnx.write_manifest(Path(tmp), 8, result)
        check("candidate records the measured arm and view",
              manifest["cv_arm"] == "gru@albu_v1" and manifest["view"] == "full")
        check("candidate binds training labels and CV run",
              manifest["labels_sha256"] == result["labels_sha256"] and manifest["cv_run_id"] == "test-run")


def test_export_cannot_write_live_models() -> None:
    """An explicit --out cannot bypass the candidate/promotion boundary."""
    with tempfile.TemporaryDirectory(prefix="bunny-live-export-") as tmp:
        root = Path(tmp)
        gate = root / "gate_result.json"
        gate.write_text("keep this deployed gate")
        with patch.object(export_onnx, "MODELS_DIR", root), \
                patch.object(sys, "argv", ["export_onnx", "--out", str(root)]):
            try:
                export_onnx.main()
                check("export refuses the live models directory", False)
            except SystemExit as err:
                check("export refuses the live models directory", "live models directory" in str(err))
        check("refusal leaves deployed metadata untouched", gate.read_text() == "keep this deployed gate")


def main() -> None:
    tests = (
        test_head_exports_with_dynamic_batch_axis,
        test_head_export_rejects_a_stale_checkpoint,
        test_class_count_is_derived_from_the_ethogram,
        test_export_requires_matching_training,
        test_export_cannot_write_live_models,
    )
    for fn in tests:
        print(f"\n{fn.__doc__.splitlines()[0]}")
        fn()

    finish("export guard")


if __name__ == "__main__":
    main()
