"""Promoted window and metadata must drive runtime, independent of later training."""
import contextlib
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.lib.camera_health import CameraHealth, view_moved
from app.routers import model
from inference.deployment import read_promoted
from inference.detector import RabbitDetector
from scripts import bench_pi, score_detector, score_visits, zone_visits
from shared.frames import FFMPEG
from shared.labels import LABELS
from tests.checks import check, finish


def exercise_model_bundle(root):
    source = root / "bundle-source"
    source.mkdir()
    artifacts = {"backbone_int8.onnx": b"backbone", "head.onnx": b"head graph",
                 "head.onnx.data": b"external head weights"}
    for name, data in artifacts.items():
        (source / name).write_bytes(data)
    manifest = {"labels": LABELS, "window": 12, "view": "full", "artifacts": {
        name: hashlib.sha256(data).hexdigest() for name, data in artifacts.items()
    }}
    (source / "promoted.json").write_text(json.dumps({"manifest": manifest}))
    tool = Path(__file__).resolve().parents[2] / "deploy" / "pi" / "model_bundle.py"
    archive = root / "model.tar.gz"

    def run(*args):
        return subprocess.run([sys.executable, str(tool), *map(str, args)],
                              capture_output=True, text=True, timeout=10)

    result = run("pack", source, archive)
    check("model bundle packs a promotion and its external weights", result.returncode == 0,
          result.stderr)
    if result.returncode != 0:
        return
    destination = root / "bundle-destination"
    destination.mkdir()
    with tarfile.open(archive) as bundle:
        check("model bundle includes every manifest artifact and the promotion record",
              set(bundle.getnames()) == {*artifacts, "promoted.json"})
        bundle.extractall(destination, filter="data")
    result = run("verify", destination)
    check("transferred bundle verifies independently of training files", result.returncode == 0,
          result.stderr)
    (destination / "head.onnx.data").unlink()
    result = run("verify", destination)
    check("model bundle refuses missing external weights", result.returncode != 0
          and "missing head.onnx.data" in result.stderr, result.stderr)
    (destination / "head.onnx.data").write_bytes(b"wrong weights")
    result = run("verify", destination)
    check("model bundle refuses changed external weights", result.returncode != 0
          and "sha256 mismatch for head.onnx.data" in result.stderr, result.stderr)


def exercise(root):
    check("absent promotion has no deployment record", read_promoted(root) is None)
    record = {"manifest": {"labels": LABELS, "window": 12, "view": "full", "cv_arm": "gru@albu_v1"},
              "gate_result": {"cv": {"macro_f1": 0.61}}}
    (root / "promoted.json").write_text(json.dumps(record))
    (root / "head.onnx").touch()
    (root / "backbone_int8.onnx").touch()
    # A newer candidate must not change what the deployed panel describes.
    (root / "train_result.json").write_text(json.dumps({"window": 4, "val_acc": 1.0}))
    with patch.object(model, "MODELS_ONNX_DIR", root):
        result = model._read_deployed_model()
    check("panel reads promoted labels and window", result["labels"] == LABELS and result["window"] == 12)
    check("panel shows recorded OOF score instead of a later selection score",
          result["cvMacroF1"] == 0.61 and "valAcc" not in result)
    check("panel records the deployed arm", result["arm"] == "gru@albu_v1")
    (root / "promoted.json").unlink()
    with patch.object(model, "MODELS_ONNX_DIR", root):
        check("panel reports no promoted model", model._read_deployed_model() == {"exists": False})
    for name, changed in (("an unknown view", {"view": "zoom"}), ("stale vocabulary", {"labels": ["normal"]}),
                          ("zero window", {"window": 0})):
        bad = {**record, "manifest": {**record["manifest"], **changed}}
        (root / "promoted.json").write_text(json.dumps(bad))
        try:
            read_promoted(root)
            check(f"runtime refuses {name}", False)
        except ValueError:
            check(f"runtime refuses {name}", True)


def exercise_benchmark(root):
    models = root / "models"
    models.mkdir()
    cache = models / "cache"
    cache.mkdir()
    (cache / "manifest.json").write_text(json.dumps({"window": 8}))
    record = {"manifest": {"labels": LABELS, "window": 12, "view": "full"}}
    promotion = models / "promoted.json"
    promotion.write_text(json.dumps(record))
    shapes = {}

    def bench(name, path, make_input):
        shapes[name] = make_input().shape
        return None

    with patch.object(bench_pi, "MODELS_DIR", models), \
            patch.object(bench_pi, "embedding_dim", return_value=1280), \
            patch.object(bench_pi, "bench_session", side_effect=bench), \
            contextlib.redirect_stdout(io.StringIO()) as output:
        bench_pi.main()
        check_window = shapes["head"] == (1, 12, 1280)
        (cache / "manifest.json").unlink()
        bench_pi.main()
        check_no_cache = shapes["head"] == (1, 12, 1280)
        rejected = []
        for manifest in (None, {**record["manifest"], "labels": ["normal"]},
                         {**record["manifest"], "view": "zoom"},
                         {**record["manifest"], "window": 0}):
            if manifest is None:
                promotion.unlink()
            else:
                promotion.write_text(json.dumps({"manifest": manifest}))
            try:
                bench_pi.main()
                rejected.append(False)
            except ValueError:
                rejected.append(True)
    check("benchmark uses the promoted twelve-frame window over cache eight", check_window)
    check("benchmark needs no training cache", check_no_cache)
    check("benchmark identifies the current CPU host", "CPU inference benchmark on " in output.getvalue())
    check("benchmark validates promotion presence, labels, view, and window", all(rejected))
    check("benchmark imports no torch or training modules", "torch" not in sys.modules
          and not any(name.startswith("training.") for name in sys.modules))


def exercise_camera_health():
    health = CameraHealth()
    edges = np.zeros((90, 160), dtype=np.float32)
    edges[:, :80] = 40
    health.observe(edges)
    health.observe(edges * 0.6)
    shifted = edges[:, ::-1]
    for _ in range(2):
        health.observe(shifted)
    check("brief obstruction leaves the reference intact", health.issue is None)
    health.observe(shifted)
    check("sustained view change raises a warning", health.issue == "view_changed")
    health.reset_reference()
    health.observe(shifted)
    check("accept the new camera view", health.issue is None and health.reference is not None)
    room = np.random.default_rng(0).integers(40, 200, (9, 16), dtype=np.uint8).repeat(10, 0).repeat(10, 1)
    haze = (room * 0.1 + 60).astype(np.uint8)
    check("tell camera movement from infrared haze",
          not view_moved(room, haze) and not view_moved(room, np.roll(room, 1, axis=1))
          and view_moved(room, np.roll(room, 3, axis=1)) and view_moved(room, np.roll(haze, -3, axis=0)))


def exercise_zones(root):
    clip = root / "gap.webm"
    subprocess.run([
        FFMPEG, "-loglevel", "error", "-f", "lavfi", "-i", "color=size=160x90:rate=5:duration=1.6",
        "-vf", "select='not(eq(n,4))'", "-fps_mode", "passthrough", "-c:v", "libvpx", str(clip),
    ], check=True)
    box = np.array([64, 36, 192, 288])
    detector = Mock(spec=RabbitDetector)
    detector.detect.side_effect = [[box, box], [], [box], [box], [box], [box], []]
    result = zone_visits.analyze(clip, detector, {"rug": [0, 0.6, 0.5, 1]})
    check("bridge missed detections but split visits at a recording gap",
          result["zones"]["rug"] == {"observed_seconds": 1.0, "visits": [[0, 0.8], [1, 1.4]]})
    path = root / "visits.jsonl"
    path.write_text(json.dumps(result) + "\n")
    reference = {"zones": {"rug": [0, 0.6, 0.5, 1]}, "clips": {clip.name: {"rug": [[0, 2], [2, 4]]}}}
    check("a merged detection can match only one visit at half overlap",
          score_visits.score(reference, path)["rug"] ==
          {"clips": 1, "matched": 1, "missed": 1, "extra": 1, "splits": 0, "merges": 1})
    check("count fragments separately from matches",
          score_visits.score_visits([[0, 10]], [[0, 5], [7, 10]]) ==
          {"matched": 1, "missed": 0, "extra": 1, "splits": 1, "merges": 0})


def exercise_detector(root):
    jpeg = io.BytesIO()
    Image.new("RGB", (640, 360)).save(jpeg, "JPEG")
    with patch("inference.detector.ort.InferenceSession") as session:
        model_session = session.return_value
        model_session.get_inputs.return_value[0].shape = [1, 3, 320, 320]
        model_session.get_outputs.return_value[0].shape = [1, 5, 2]
        detector = RabbitDetector(Path("rabbit.onnx"))
        model_session.run.return_value = [np.zeros((1, 5, 2))]
        check("empty detections preserve JPEG bytes", detector.annotate(jpeg.getvalue()) == jpeg.getvalue())
        model_session.run.return_value = [np.array([[[100, 105], [120, 120], [40, 40],
                                                     [40, 40], [0.9, 0.6]]], dtype=np.float32)]
        image = root / "frame.jpg"
        image.write_bytes(jpeg.getvalue())
        image.with_suffix(".txt").write_text("0 0.3125 0.277778 0.125 0.222222\n")
        result = Image.open(io.BytesIO(detector.annotate(jpeg.getvalue())))
        check("undo letterboxing and suppress duplicate boxes",
              result.getpixel((160, 100))[1] > 150 and result.getpixel((170, 100))[1] < 70)
        # Both boxes match the same rabbit but overlap too little for NMS.
        model_session.run.return_value[0][0, 0] = [90, 110]
        check("score a rabbit only once", score_detector.score(detector, [image], root) == (1, 1, 1))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="bunny-deployment-") as directory:
        exercise_detector(Path(directory))
        exercise_zones(Path(directory))
        exercise_camera_health()
        exercise(Path(directory))
        exercise_model_bundle(Path(directory))
        exercise_benchmark(Path(directory))
    finish("deployment")
