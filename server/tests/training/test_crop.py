"""Regression gate for the crop view.

What this pins down:
  - RabbitCrop follows one rabbit using past frames only, holds its square
    through missed detections and falls back to the full frame.
  - extract_frames --view crop writes its own manifest, training variants and
    eval embeddings, and leaves the full view untouched.
  - crossval.py runs crop only as paired arms, and train.py can fit one for
    deployment. The logistic head gives the probabilities crossval scored.

Hermetic: synthetic clips, stub detector and backbone, temp dirs.

Usage (from server/, training venv):
    .venv-train/bin/python tests/training/test_crop.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from shared import frames as F
from shared.labels import LABELS
from tests.checks import check, finish
from tests.training import test_cache_v2 as TC
from tests.training import test_crossval_guards as TG
from training import cache as C
from training import crop
from training import crossval as CV
from training import extract_frames as X
from training import train as T
from training.splits import make_folds


class BrightSquare:
    """Stands in for the YOLO export: boxes the bright pixels."""

    def __init__(self, path: Path):
        pass

    def detect(self, image) -> list[np.ndarray]:
        ys, xs = np.nonzero(np.asarray(image).min(axis=2) > 200)
        return [np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)] if len(xs) else []


def raises(fn, needle: str) -> tuple[bool, str]:
    try:
        fn()
    except SystemExit as err:
        return needle in str(err), str(err)[:200]
    return False, "did not raise"


def test_follow() -> None:
    """The live rule: follow one rabbit, hold through misses, then fall back."""
    def at(x, y, side=60):
        return np.array([x - side / 2, y - side / 2, x + side / 2, y + side / 2], dtype=float)

    follow = crop.RabbitCrop()
    check("no detection yet uses the full frame", follow.update([]) is None)
    square = follow.update([at(60, 60), at(300, 200)])
    check("the first rabbit is the one nearest the center", square == (255, 155, 90), str(square))
    square = follow.update([at(340, 200), at(300 - 120, 200)])
    check("then the nearest to the last position", square == (295, 155, 90), str(square))
    held = [follow.update([]) for _ in range(crop.HISTORY)]
    check("a missed rabbit keeps its square", held == [square] * crop.HISTORY, str(held))
    check("a long miss uses the full frame", follow.update([]) is None)
    left, top, side = follow.update([at(635, 355)])
    check("the square stays inside the frame", (left + side, top + side) == (crop.FRAME_W, crop.FRAME_H))


def make_moving_clip(path: Path, x0: int, speed: int) -> None:
    subprocess.run(
        [F.FFMPEG, "-f", "lavfi", "-i", "color=c=0x406080:size=320x240:rate=15:duration=2",
         "-f", "lavfi", "-i", "color=c=white:size=40x30:rate=15:duration=2",
         "-filter_complex", f"[0][1]overlay=x='{x0}+t*{speed}':y=150",
         "-c:v", "libvpx", "-b:v", "800k", "-loglevel", "error", "-y", str(path)],
        check=True,
    )


def test_build_crop_view(tmp: Path) -> None:
    """--view crop shares the frames tier and leaves the full view alone."""
    rec = tmp / "crop-rec"
    rec.mkdir()
    moving = ["recording-clip-2026-08-01T10-00-00-000Z.webm", "recording-clip-2026-08-01T10-05-00-000Z.webm"]
    empty = "recording-clip-2026-08-02T10-00-00-000Z.webm"
    make_moving_clip(rec / moving[0], 40, 60)
    make_moving_clip(rec / moving[1], 180, -50)
    make_moving_clip(rec / empty, 400, 0)  # the square is outside the frame, so nothing is detected
    labels_json = tmp / "crop-labels.json"
    labels_json.write_text(json.dumps({moving[0]: LABELS[0], moving[1]: LABELS[1], empty: LABELS[0]}))
    cache = tmp / "crop-cache"
    kw = dict(cache_dir=cache, labels_json=labels_json, recordings_dir=rec,
              backbone=TC.StubBackbone().eval(), backbone_name="stub")
    full = X.build_cache(**kw)
    full_bytes = {p.relative_to(cache): p.read_bytes() for p in cache.rglob("*") if p.is_file()}
    detector = tmp / "detector.onnx"
    detector.write_bytes(b"stub")
    with patch.object(crop, "RabbitDetector", BrightSquare):
        cropped = X.build_cache(**kw, view="crop", detector_path=detector)
        one = str(rec / moving[0])
        sample, _ = crop.cropped_sample(one, 1, BrightSquare(detector))

    check("crop has its own manifest", C.manifest_path(cache, view="crop").name == "manifest.crop.json"
          and C.load_manifest(cache, view="crop")["view"] == "crop")
    check("full manifest records view full", full["view"] == "full")
    check("crop manifest records the crop parameters", cropped.get("crop_params") == crop.crop_params(detector))
    check("full-view files untouched by the crop build",
          all((cache / rel).read_bytes() == data for rel, data in full_bytes.items()))
    names = [n for c in cropped["clips"] for n in [*c["variants"], *c["eval"].values()]]
    check("crop embeddings are separate files",
          all(".crop." in n for n in names) and not {Path("emb") / n for n in names} & set(full_bytes))

    check("moving clips are cropped, an empty one is not",
          cropped["cropped"] == {moving[0]: 1.0, moving[1]: 1.0, empty: 0.0}, str(cropped["cropped"]))
    check("the crop is centered on the rabbit", (sample[0, 100:124, 100:124] > 200).all()
          and (sample[0, 0] < 200).all())

    by_name = {c["filename"]: c for c in cropped["clips"]}
    full_by_name = {c["filename"]: c for c in full["clips"]}
    emb = cache / "emb"

    def same(a: str, b: str) -> bool:
        return np.array_equal(np.load(emb / a), np.load(emb / b))

    mc, mf = by_name[moving[0]], full_by_name[moving[0]]
    check("a cropped clip embeds differently from the full view",
          not same(mc["variants"][0], mf["variants"][0]) and not same(mc["eval"]["8"], mf["eval"]["8"]))
    kept = np.load(cache / "frames" / mc["eval"]["8"])
    check("the cropped eval frames are kept for evaluate.py", np.array_equal(
        X.embed_frames(kw["backbone"], kept), np.load(emb / mc["eval"]["8"])))
    CV.check_caches_comparable(full, cropped, "gru", "gru@crop")
    check("full and crop caches are a valid paired comparison", True)


def _crop_manifest(cache: Path, manifest: dict, seed: int) -> dict:
    """A synthetic crop-view manifest: same clips, different training and eval
    embeddings, under the crop view's file names."""
    rng = np.random.default_rng(seed)
    emb = cache / "emb"
    other = json.loads(json.dumps(manifest))
    for clip in other["clips"]:
        fn = clip["filename"]
        new = []
        for k, old in enumerate(clip["variants"]):
            x = np.load(emb / old)
            np.save(emb / C.variant_name(fn, k, view="crop"), (x + rng.normal(0, 0.3, x.shape)).astype(np.float32))
            new.append(C.variant_name(fn, k, view="crop"))
        clip["variants"] = new
        for w, old in list(clip["eval"].items()):
            x = np.load(emb / old)
            np.save(emb / C.eval_name(fn, int(w), "crop"), (x + rng.normal(0, 0.3, x.shape)).astype(np.float32))
            clip["eval"][w] = C.eval_name(fn, int(w), "crop")
    other["view"] = "crop"
    C.manifest_path(cache, view="crop").write_text(json.dumps(other))
    return other


def test_crossval_crop_arm(tmp: Path) -> None:
    """Crop arms run paired on identical folds, never as primary, and can be deployed."""
    cache = tmp / "cv-cache"
    manifest = TG.build_cache(cache)
    crop_manifest = _crop_manifest(cache, manifest, seed=2)

    folds = make_folds([c["filename"] for c in manifest["clips"]], [c["label"] for c in manifest["clips"]],
                       n_splits=TG.CFG["n_splits"], n_inner=TG.CFG["n_inner"], repeats=TG.CFG["repeats"],
                       seed=TG.CFG["seed"])
    leak_free, eval_cropped = True, True
    for f in folds:
        for tr_idx, ev_idx in [(f.train, f.eval), *f.inner]:
            tr, ev = C.split_entries(crop_manifest, tr_idx, ev_idx, cache_dir=cache)
            leak_free &= not ({e["filename"] for e in tr} & {e["filename"] for e in ev})
        eval_cropped &= all(crop_manifest["clips"][i]["eval"][str(TG.WINDOW)].endswith(
            f".crop.eval{TG.WINDOW}.npy") for i in f.eval)
    check("no crop variant of an eval clip is trained on, outer or inner", leak_free)
    check("crop eval clips are scored on their crop eval sample", eval_cropped)

    kw = dict(cache_dir=cache, quick=True, arms=["gru"], **TG.CFG)
    base = CV.crossval(out_dir=tmp / "cv-base", **kw)
    paired = CV.crossval(out_dir=tmp / "cv-crop", views=["full", "crop"], **kw)
    check("paired run has gru and gru@crop", set(paired["arms"]) == {"gru", "gru@crop"}, str(sorted(paired["arms"])))
    check("primary gru result unchanged by adding the crop arm",
          paired["arms"]["gru"]["pooled_oof"]["macro_f1"]["mean"] == base["arms"]["gru"]["pooled_oof"]["macro_f1"]["mean"])
    pc = paired.get("paired_extra", {}).get("gru@crop", {})
    check("corrected paired test gru@crop vs gru reported",
          "p_two_sided" in pc.get("corrected_resampled_t", {})
          and len(pc.get("differences", [])) == TG.CFG["repeats"] * TG.CFG["n_splits"], str(pc)[:200])
    check("arm_cache records gru@crop on the crop view",
          paired["arm_cache"]["gru@crop"] == {"aug_policy": "legacy", "view": "crop"})
    check("every arm carries a grouped bootstrap CI on macro-F1",
          all("ci95" in a["pooled_oof"]["macro_f1"].get("group_bootstrap", {}) for a in paired["arms"].values()))
    lines = [json.loads(x) for x in (tmp / "cv-crop" / "runs" / "index.jsonl").read_text().splitlines()]
    check("index.jsonl records each arm's view", {(x["arm"], x["view"]) for x in lines}
          == {("gru", "full"), ("gru@crop", "crop")})

    ok, msg = raises(lambda: CV.crossval(out_dir=tmp / "cv-bad", views=["crop"], **kw), "primary view")
    check("crossval refuses crop as the primary view", ok, msg)

    out = tmp / "cv-crop"
    tr = T.train_all_clips(cache, out, seed=0, arm="gru@crop")
    check("train fits a crop arm on the crop cache", tr["view"] == "crop" and tr["cv_arm"] == "gru@crop")
    clips = list(range(len(manifest["clips"])))
    entries, _ = C.split_entries(crop_manifest, clips, [], cache_dir=cache)
    _, scored = C.split_entries(crop_manifest, [], clips, cache_dir=cache)
    head = T.fit_arm("static_logreg@crop", entries, {"C": 0.1}, seed=0)
    probs = torch.softmax(head(T.eval_tensors(scored)[0]), dim=1).detach().numpy()
    check("the logistic head reproduces crossval's probabilities",
          np.allclose(probs, CV.fit_logreg(entries, scored, C=0.1, seed=0)["probs"], atol=1e-5))
    ok, msg = raises(lambda: T.train_all_clips(cache, out, seed=0, arm="gru@nope"), "no arm 'gru@nope'")
    check("train refuses an arm the CV run does not have", ok, msg)
    tr = T.train_all_clips(cache, out, seed=0, arm="gru")
    check("the primary arm trains from the same run", tr["cv_arm"] == "gru" and tr["view"] == "full")

    stale = json.loads((out / "cv_result.json").read_text())
    del stale["arm_cache"]
    (out / "cv_result.json").write_text(json.dumps(stale))
    ok, msg = raises(lambda: T.train_all_clips(cache, out, seed=0, arm="gru"), "Re-run crossval.py")
    check("train refuses a cv_result without per-arm cache records", ok, msg)


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bunnycrop-"))
    try:
        for fn, needs_tmp in (
            (test_follow, False),
            (test_build_crop_view, True),
            (test_crossval_crop_arm, True),
        ):
            print(f"\n{fn.__doc__.splitlines()[0]}")
            fn(tmp) if needs_tmp else fn()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    finish("crop view")


if __name__ == "__main__":
    main()
