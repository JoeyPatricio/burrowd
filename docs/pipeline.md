# Training pipeline

Commands run from `server/`. Training needs labeled clips in
`data/recordings/` and `data/labels.json`. It skips `recording-import-*` clips.

## The two-venv rule

| | `.venv` | `.venv-train` |
|---|---|---|
| Python | 3.14 | 3.12 |
| torch | no | CPU build |
| Runs | server, agent, `tests/`, `promote`, `calibrate_gate` | the rest of `training/` |
| On the Pi | yes | no |

```bash
uv sync --frozen --python 3.14 --group dev
UV_PROJECT_ENVIRONMENT=.venv-train uv sync --frozen --python 3.12 --group train
```

To change a dependency, edit `pyproject.toml`, run `uv lock`, then regenerate
the requirements files:

```bash
uv export --frozen --no-hashes --no-annotate --no-emit-project --output-file requirements.txt
uv export --frozen --no-hashes --no-annotate --no-emit-project --emit-index-url --group train --output-file requirements-train.txt
```

## Visual search in Label Studio

Build a private DINOv2 index from the recording pool on the training machine.
This example excludes December 18 UTC and later. If `HOLDOUT_CUTOFF` is set
locally, the earlier cutoff wins. When working from a copy, pass the Pi's
cutoff or an earlier date. Keep prospective holdout footage off the training
machine.

```bash
.venv-train/bin/python -m training.index_clips --before 2026-12-18
```

The first run downloads DINOv2 ViT-S/14 weights through timm. Each vector
averages eight normalized frame embeddings and is normalized again for cosine
search. Rebuilding reuses unchanged files by SHA-256 and removes clips absent
from the current pool. Copy `server/models/cache/dinov2.npz` to the same
private path on the server. The server needs NumPy and reads the index on
each search. Keep the index out of Git.

In the first pass, **Find similar clips** uses the current indexed clip as
the reference. **Review diverse clips** starts near the center of the
unlabeled pool, then picks clips least similar to those already selected.
Both return up to 12 unlabeled clips. Review the videos and check only those
that share one behavior code. A batch cannot overwrite a saved label or
include a held-out clip. Blind re-coding has no search or batch controls.

## The order

```
extract_frames -> crossval -> train --all-clips -> export_onnx -> evaluate
               -> promote -> verify_predictor_parity -> calibrate_gate
```

```bash
TRAIN=.venv-train/bin/python
RUN=.venv/bin/python
```

### 1. Extract and embed

```bash
$TRAIN -m training.extract_frames [--eval-windows 8 12] [--aug-policy legacy|albu_v1] [--view full|crop]
```

Writes frames, 1280-d embeddings, and a manifest to `models/cache/`. Frames
sit one second apart (`FRAME_SECONDS` in `shared/frames.py`), so an 8-frame
window spans 7 s and fits an 8 s clip. The exported model records the spacing
and the agent runs at it. `AGENT_FRAME_SECONDS` only applies while no model is
promoted. Shorter clips fall back to an even spread. Archive any cache built
before schema 3, since its spacing varied with clip length. Re-runs reuse the
frames. `albu_v1` is an experiment: compare it with
`crossval --aug-policies` and adopt it only if it wins.

`crop` follows one rabbit with the detector in `models/rabbit.onnx`, or the one
passed as `--detector`. Use the detector deployed on the Pi. The manifest
records its SHA-256. The shipped model uses this view, so build both: `full`
first, then `crop`.

### 2. Cross-validate

```bash
$TRAIN -m training.crossval --views full crop [--repeats 5] [--n-splits 5] [--n-inner 4]
```

The only step whose numbers are results. Repeated, nested, grouped CV over
`majority`, `static_logreg`, `static_meanstd_mlp`, and `gru` on shared folds. `--views full crop` adds
`static_logreg@crop` and `gru@crop`.
Writes `models/cv_result.json` and `models/cv_oof.npz`. It refuses to run if a
class has fewer clips or groups than `--n-splits`. `--quick` is for smoke
tests only.

### 3. Fit the deployable head

```bash
$TRAIN -m training.train --all-clips [--arm static_logreg@crop]
```

Trains on every clip with the config CV selected. `--arm` takes any
`static_logreg` or `gru` arm from the CV run and defaults to
`static_logreg@crop`. `--fold R:K` fits one outer
fold for debugging.

### 4. Export

```bash
$TRAIN -m training.export_onnx [--detector ../notes/detector/tray.onnx]
```

Writes the fp32 backbone, `head.onnx`, and a manifest to `models/candidate/`,
replacing any earlier candidate. A crop candidate also carries its detector as
`rabbit.onnx`, and export refuses any other detector than the one the crop cache
used. Promoting it replaces the detector behind the camera preview. Swapping
`rabbit.onnx` later changes what a promoted crop model sees, so retrain instead.

### 5. Evaluate

```bash
$TRAIN -m training.evaluate
```

Writes `candidate/gate_result.json` and exits 1 if a gate fails.

| Gate | Fails when |
|---|---|
| G1 | head output width isn't `len(LABELS)` |
| G2 | batched output differs from one-at-a-time output (1e-5) |
| G3 | ONNX head differs from the torch head (1e-4) |
| G5 | the exported pipeline predicts one class for every clip |
| G6 | the arm doesn't beat full-frame `static_logreg` in CV, a GRU doesn't beat `static_logreg` on its own view, provenance mismatches, or the CV run was `--quick` |
| G7 | OOF macro-F1 is more than one sd below the deployed model's |

### 6. Promote

```bash
$RUN -m training.promote [--force "reason"]
```

Archives the current models, installs the candidate, and writes
`models/promoted.json`. `--force` skips the gate but not the hash check. Restart
the agent afterwards.

### 7. Verify runtime parity

```bash
$TRAIN -m training.verify_predictor_parity
```

### 8. Calibrate the alert threshold

```bash
$RUN -m training.calibrate_gate [--arm static_logreg@crop]
```

Shows what each `AGENT_INTEREST_THRESHOLD` would have caught. Calibrate the arm
you deployed.

## Reports

- `training.reliability`: Cohen's kappa for the blind re-code.
- `training.recoding_report`: v1 labels against the v2 recode.
- `training.pose_features`, `training.learning_curve`, `training.figures`:
  research reports and figures.
- `scripts/bench_pi.py`: inference latency on the Pi.

## After an ethogram change

1. Move `models/cache/`, `head_state.pt`, `train_result.json`, and the result
   JSONs to `models/archive/<ethogram-version>/`.
2. Recode every clip. Don't write a mapping script.
3. Re-run from step 1.

The agent runs motion-only until a new head is promoted.

## Optional rabbit boxes

The private camera view uses a separate single-class YOLO11n detector.
Place the export at `server/models/rabbit.onnx` and restart FastAPI. Use a
fixed square RGB input and raw output shaped `[1, 5, anchors]` without embedded
non-maximum suppression. The weights stay local to the camera installation.

Select **Show boxes** in the owner camera view. The server draws boxes on
the matching JPEG at up to five frames per second while someone watches.
The original stream, saved clips and behavior alerts are independent of this
preview. Remove the detector and restart FastAPI to disable the option.

### Check camera health

The private camera page shows **Detail**, the mean edge strength in a
160 × 90 grayscale frame sampled once a second. Compare readings at the
same angle and lighting. A score below 5 can indicate glare, darkness,
blur or a blocked lens. During the December 19 review, clear infrared
frames scored around 14 to 16 and the hazy frames around 4.

The server compares edge positions against the first frame scoring at
least 10 after startup or reset. Three consecutive large changes trigger
a warning. A person blocking the view can also trigger it. Check the lens
and framing, then choose **Use current view** to learn a new reference.
Recheck saved zones after moving the camera. Small shifts can go unnoticed.

Ten seconds of byte-identical JPEGs trigger a frozen-frame warning. Ten
seconds without a frame means offline. These checks run in memory and do
not change recording, behavior predictions or alert settings.

The server logs a camera outage when the feed stops for a minute or more,
including while the server itself is down. **View heatmap** lists the
outages for the selected UTC day apart from samples where the camera was
running but no rabbit was detected. Turning monitoring off also counts as
an outage. The detector misses some visible rabbits, so an empty sample
does not prove the rabbits were out of view. The log starts with the first
frame after this version is installed.

### Compare preview detectors

Run the scorer from `server/` with the runtime environment. For example,
to compare two local exports on the reviewed December 19 frames, run

```sh
D=../notes/detector
.venv/bin/python -m scripts.score_detector "$D/clean" 2026-12-19 "$D/tray.onnx" "$D/cross.onnx"
```

The dataset needs `images/<split>/*.jpg` and matching `labels/<split>/*.txt`.
Each YOLO row contains class 0, center x, center y, width and height in
normalized image coordinates. Use an empty file for a frame without rabbits.
The scorer uses the live confidence and suppression thresholds. In descending
confidence order, each prediction matches the remaining rabbit with the
highest IoU if that IoU is at least 0.50. Unmatched predictions count as
false positives. Keep prospective behavior holdout footage out of comparisons.

### Daily heatmaps

On the private camera page, choose **Edit zones** to capture a still.
Draw and name each rectangle, then choose **Save zones**. The server
stores the current layout in `data/zones.json`. **View heatmap** shows
the selected UTC day's recordings. Choose **Refresh** to check progress.
Brighter areas have more detected box bottom centers. Visit counts restart
at each clip boundary. Sampled seconds exclude gaps between clips.
Select a visit count to see clip times in UTC and the start and end
offsets in each recording. Select **Play** to open the recording in a new
tab at the first detected sample. Playback continues past the visit.

After watching the clip, select **Correct**, **False positive** or
**Uncertain** beside the visit. Choose **Unreviewed** to clear the decision.
Open **All visits** to see counts by review status for the selected zone
and day. Select **Unreviewed** to work through the remaining clips. Each
visit leaves the filtered list after its review saves. Choose
**False positive** to replay rejected visits.

Select **Show clips without detected visits** to check for misses in that
zone. If the visit count is zero, select **0** to open this list directly.
Only processed clips with samples appear. Watch the entire recording and
choose **No visit**, **Missed visit** or **Uncertain**. Each decision covers
one clip, even if several visits were missed. This list excludes clips with
a detected visit, so it cannot measure overall visit recall.

The server saves each change in `data/visit-reviews.json`. Reviews apply to
one recording, detector version, zone rectangle and, for detected visits,
one visit interval. Changing any of these can reset the review status.
Reviews leave the heatmap, visit counts and training labels unchanged.

Choose **Show 7-day trends** and select a zone. The table ends on the
selected UTC day. Each percentage divides the zone's observed seconds by
the sampled seconds in processed clips, including frames without detections.
A day with no usable samples shows **No data**. The clip column compares
usable recordings with the total eligible for that day.

**Scheduled clips only** starts checked because motion recording favors
activity. Clear it to include motion and other eligible clips. Compare
days with similar coverage and camera positions. The same rabbit can
appear in overlapping zones, so percentages need not add up to 100%.

The [Pi timer](../deploy/pi/README.md#7-start-the-server-and-agent) caches
detections in `data/heatmaps/`, skipping imports. Holdout clips add to the
visit counts, sampled seconds and trends. Their visit times, recordings,
reviews and heatmap positions stay hidden.
The worker processes up to five clips per run, newest first. It drops
cached results when a recording disappears or the detector changes.
Editing zones recalculates counts for every day using the latest layout.

Saving zones also stores the camera view. Zone stats and trends skip clips
whose view sits at least 8 pixels away in the 640 × 360 frame. The heatmap
still shows their detections. After moving the camera, redraw the zones and
save them. Clips from the old angle then drop out of the zone stats. Zones
saved before this check, or while the camera is offline, have no stored view,
so nothing is skipped until you save them again. Small shifts, zoom and
rotation can go unnoticed.

### Hourly activity log

While a promoted model runs, the server adds up each UTC hour in
`data/activity/<day>.json`. `seconds` is the time observed and `motion` divided
by `seconds` is the mean motion level. `states` splits the time the crop was
following a rabbit by predicted state, and `unseen` is the rest. The detector
misses some visible rabbits, so `unseen` doesn't prove the room was empty.
Hours without an `unseen` key are older and count empty frames as behavior.
Full-frame models have no detector, so they never write the key.
Gaps over 30 seconds count as unobserved. The totals don't depend on clips, so
deleting recordings leaves them alone. They carry the model's mistakes, and
hopping and grooming are the least reliable. A server restart loses up to a
minute.

### Daily routine

On the private camera page, open **View heatmap** and choose **Show daily
routine**. The table lists the selected UTC day and the seven before it.
**Moving** adds hopping and running, since the model mostly confuses them with
each other. Hours observed for under 45 minutes and hours without an `unseen`
key are left out.

Feeding, moving and motion are compared with each earlier day over the hours
both have. A day needs at least half of the selected day's hours to count.
With five or more such days, a value is reported when it is under half or over
double the typical earlier day. Those limits are a starting guess, not
calibrated on real days. Check **No rabbit** and the camera outages before reading low feeding
as a missed meal. A day in progress is compared over its finished hours.

### Daily summary email

`scripts.daily_summary` reports a finished UTC day using the same comparison,
plus zone visits and time not observed. Visits come only from scheduled clips,
so they undercount the day. Each zone is compared with the same UTC hours on
the seven days before, scaled to the footage each day has. It needs five
usable days, and a zone with under 10 visits both today and usually gets no
verdict, since such counts halve or double by chance. Holdout clips add to the
counts, and the email never names or links a clip. Without `--send` it prints
instead of emailing:

```bash
.venv/bin/python -m scripts.daily_summary --day 2026-12-25
```

The [Pi timer](../deploy/pi/README.md#7-start-the-server-and-agent) sends it at
00:15 UTC and retries every 15 minutes if sending fails. It doesn't depend on
the dashboard's email alerts switch, which only controls behavior alerts.

### Estimate zone visits offline

Export `zones.json` from the editor to run the command below. Use
**Load JSONL** in the heatmap dialog to view `visits.jsonl` locally.
Repeated entries for the same clip path use the last result.

Use short clips from one fixed camera angle. The script decodes each clip
into memory at 640 × 360. Define rectangles as fractions of frame width
and height in left, top, right, bottom order, measured from the upper left.
For example, save this as `zones.json` for the December 19 morning view.

```json
{
  "rear_tray": [0.21, 0.24, 0.34, 0.40],
  "bowl_area": [0.23, 0.46, 0.42, 0.63]
}
```

From `server/`, run the following with local recordings outside the behavior
holdout. Recheck the rectangles against the frame after moving the camera.

```sh
.venv/bin/python -m scripts.zone_visits ../notes/detector/dim.onnx zones.json clip.webm > visits.jsonl
```

Each line describes one clip. Each sample contains a zero-based 200 ms bin
number and the normalized detection boxes. The script takes the first
available frame in each bin. A zone is occupied when the bottom center of
any rabbit box falls inside it. Two rabbits in one zone count once.

A visit requires two occupied samples. Up to two intervening samples without
a detection in the zone can belong to the same visit. Missing video bins
and clip boundaries always split visits. The time pairs in `visits` are
clip-relative seconds with an exclusive end. Only occupied bins in confirmed
visits contribute to `observed_seconds`, so this can be shorter than the
visit span. Zero means no confirmed observation. Proximity to a bowl alone
cannot establish eating or drinking.

### Score zone visits against reviewed clips

Choose clips before inspecting predictions. Include quiet periods and watch
the full clip for each zone you score. Save the rectangles and reviewed
intervals together in `reference.json`. Use recording basenames and
zero-based 5 FPS bins with an exclusive end. In this example the visit
runs from 1.0 to 2.4 seconds. An empty list means you saw no visit.
Omit a zone from a clip if you could not judge it.

```json
{
  "zones": {"rear_tray": [0.21, 0.24, 0.34, 0.40]},
  "clips": {
    "first.webm": {"rear_tray": [[5, 12]]},
    "second.webm": {"rear_tray": []}
  }
}
```

Run from `server/` with one JSONL file per detector from `scripts.zone_visits`.
Each file must include each reviewed recording exactly once. The scorer
recomputes visits from the saved boxes using the reference rectangles.
Split intervals at missing video bins.

```sh
.venv/bin/python -m scripts.score_visits reference.json tray.jsonl dim.jsonl
```

A detection matches one reviewed visit if their intersection covers at
least half their union in time. Unmatched reviews count as missed and
unmatched detections count as extra. A timing error can produce both.
A split means multiple detections overlap one reviewed visit. A merge
means one detection overlaps multiple reviewed visits. These two counts
describe overlap regardless of whether a match passed the threshold.
