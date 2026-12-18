# Burrowd roadmap

## Resume here (2026-12-18)

- [ ] Verify **Show boxes** visually on the Pi's signed-in camera page.
- [ ] Review the 10 missed rabbits and 3 false detections on the home test frames.
- [ ] Annotate fresh sessions with dim lighting, occlusions and both rabbits.
- [ ] Tune on validation frames and measure recall on new, untouched sessions.
- [ ] Compare ByteTrack with detection alone on continuous footage.

### Current baseline

- `ssh rabbit` runs the live camera under `/opt/bunny-tracker` with `bunnycam-*` services.
- [Private preview](pipeline.md#optional-rabbit-boxes) runs YOLO11n at 512 px, up to 5 FPS.
- Pi processing time was 148 ms median and 154 ms p95 with capture running.
- Home split by date used 63 training, 13 validation and 15 test frames.
- At 0.15 confidence and 0.50 IoU, 14 of 17 predictions matched a rabbit among 24 provisional boxes (82% precision, 58% recall).
- Tracking and behavior alerts are still off. No seven-state model has been promoted.
- Server tests passed (20 passed, 1 local-data check deselected).

### Where to resume

- On the laptop, `notes/detector/` holds frames, `ground.jsonl`, corrected `boxes.txt`, splits and `score.py`.
- Run `ssh desktop`, then `cd ~/.cache/burrowd/detector` for the RTX 3060 training environment and `runs/hires/`.
- The deployed `server/models/rabbit.onnx` matches `notes/detector/hires.onnx`. Both are git-ignored.
- The Pi's last inventory had 212 behavior labels, 33 out-of-view clips and 78 unlabeled clips.
- `notes/rabbit-collection/` holds 112 unlabeled excerpts across three galleries. Keep them out of local evaluation.

## Make data collection smarter

- [ ] Match frame sampling across training, evaluation and live inference.
- [ ] Add periodic recording alongside motion capture.
- [ ] Save the segment containing the trigger and reject empty uploads.
- [ ] Reserve a [temporal holdout](ethogram.md#prospective-temporal-holdout) before indexing.
- [ ] Extract and cache DINOv2 embeddings.
- [ ] Add similarity search to Labeling Studio.
- [ ] Add bulk labeling and diverse clip selection.

## Collect outside footage alongside local recordings

- [x] Review the [Ghent rabbit dataset](https://zenodo.org/records/7248029) for bounding boxes and keypoints.
- [ ] Request access to the [annotated rearing videos](https://pmc.ncbi.nlm.nih.gov/articles/PMC11832728/).
- [ ] Import permitted online videos from URLs or local files.
- [ ] Save the source URL, video ID, timestamps and usage permissions.
- [ ] Deduplicate clips and keep each source video in one split.
- [ ] Review candidate clips against the [ethogram](ethogram.md) before labeling.
- [ ] Keep the temporal holdout exclusive to local camera footage.

## Put boxes around the rabbits

- [x] Run Grounding DINO on 96 home-camera frames and review proposals.
- [ ] Run Grounding DINO on external footage.
- [ ] Review proposed boxes in CVAT.
- [x] Train a lightweight rabbit detector.
- [x] Measure precision and recall on separate recording sessions.
- [x] Export to ONNX and verify detection accuracy.
- [x] Benchmark on the Pi while recording.
- [x] Draw live bounding boxes on the private dashboard.

## Turn detections into tracking

- [ ] Integrate ByteTrack.
- [ ] Save timestamped trajectories.
- [ ] Draw movement trails.
- [ ] Add configurable room zones.
- [ ] Track zone visits and time spent in each zone.
- [ ] Generate heatmaps and daily timelines linked to recordings.
- [ ] Measure missed visits, false visits and track breaks.

## Improve behavior recognition

- [ ] Generate rabbit-centered training clips.
- [ ] Incorporate movement features.
- [ ] Benchmark DINOv2, DINOv3 and MobileNetV4 on the same folds.
- [ ] Compare logistic regression, MLP and GRU classifiers.
- [ ] Implement active learning and track labeling time.
- [ ] Run the [blind 25% re-code](ethogram.md#reliability-protocol).
- [ ] Report macro-F1, per-class recall and confusion matrices.

## Validate alerts on the running Pi

- [ ] Compare activity alerts with seven-state behavior alerts.
- [ ] Calibrate thresholds on out-of-fold predictions.
- [ ] Measure missed events, false alerts per day and notification delay.
- [ ] Resolve the [int8 accuracy loss](../server/models/candidate/gate_result.json) or validate FP32.
- [ ] Test recording continuity and model rollback with email disabled.
- [ ] Evaluate the frozen model and alert policy on the temporal holdout.
- [ ] Pass the [promotion checks](pipeline.md) before enabling alerts.

## Detect gaps in monitoring

- [ ] Detect frozen video, blocked views and stale predictions.
- [ ] Pause zone tracking when the camera moves.
- [ ] Show camera outages and time out of view separately.
- [ ] Suppress inactivity alerts during monitoring gaps.

## Recognize individual rabbits

- [ ] Collect labeled examples of each rabbit.
- [ ] Compare appearance embeddings with tracking alone.
- [ ] Test identity recovery after crossings and occlusions.
- [ ] Flag uncertain identities for owner correction.
- [ ] Measure identity switches and time unassigned.

## Learn each rabbit's daily routine

- [ ] Establish activity and zone visit baselines by time of day.
- [ ] Highlight changes with supporting clips.
- [ ] Skip comparisons when observation coverage is low.
- [ ] Run a 24-hour water bowl load cell trial.
- [ ] Match visits to weight changes and check for spills, refills and drift.

## Recognize short events and social behavior

- [ ] Annotate binkies, yawns and scratching as separate events.
- [ ] Compare pose keypoints with tracked crops.
- [ ] Identify shared resting, grooming and chasing.
- [ ] Add event review and correction to the timeline.
- [ ] Measure missed events and false detections per hour.

## Test generalization beyond one room

- [ ] Compare training with and without external footage.
- [ ] Group clips by source and test on unseen rabbits and rooms.
- [ ] Measure labeling effort for a new camera setup.
- [ ] Reserve fresh footage for future evaluations.
- [ ] Release reproducible benchmarks and privacy-reviewed examples.
