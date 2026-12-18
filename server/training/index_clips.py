"""Build Label Studio's private visual search index on the training machine."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import timm
import torch
from torch.nn import functional as F

from app.config import MODELS_ONNX_DIR, RECORDINGS_DIR
from app.lib import holdout
from app.lib.recording_name import is_recording_filename
from shared.frames import extract_frames, normalize

MODEL = "vit_small_patch14_dinov2.lvd142m"


@torch.inference_mode()
def build_index(recordings: Path, output: Path, cutoff):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    cached = {}
    if output.exists():
        with np.load(output) as old:
            if old["model"].item() == MODEL:
                cached = dict(zip(old["hashes"], old["vectors"], strict=True))

    names, hashes, vectors = [], [], []
    for path in sorted(recordings.glob("recording-*.webm")):
        if not is_recording_filename(path.name) or holdout.is_holdout(path.name, cutoff, recordings):
            continue
        with path.open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        if digest not in cached:
            if model is None:
                model = timm.create_model(MODEL, pretrained=True, img_size=224, num_classes=0)
                model.eval().to(device)
            frames = np.stack([normalize(f) for f in extract_frames(str(path), n=8)])
            features = model(torch.from_numpy(frames).to(device))
            pooled = F.normalize(features).mean(0)
            cached[digest] = F.normalize(pooled, dim=0).cpu().numpy()
        names.append(path.name)
        hashes.append(digest)
        vectors.append(cached[digest])

    if not names:
        raise SystemExit("No eligible recordings before the cutoff")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp.npz")
    np.savez(temp, model=MODEL, names=names, hashes=hashes, vectors=vectors)
    temp.replace(output)
    print(f"Indexed {len(names)} clips before {cutoff.isoformat()} in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, help="Exclusive UTC date or ISO timestamp")
    args = parser.parse_args()
    cutoff = holdout.parse_cutoff(args.before)
    if cutoff is None or (holdout.HOLDOUT_CUTOFF_RAW and not holdout.HOLDOUT_CUTOFF):
        parser.error("Supply a valid cutoff and check HOLDOUT_CUTOFF")
    if holdout.HOLDOUT_CUTOFF:
        cutoff = min(cutoff, holdout.HOLDOUT_CUTOFF)
    build_index(RECORDINGS_DIR, MODELS_ONNX_DIR / "cache" / "dinov2.npz", cutoff)
