# Burrowd roadmap

Open work comes first and finished items are at the end. Measurements and
rollout notes are in the [detector and camera log](detector-log.md).

## Resume here (2026-12-23)

- [ ] Compare night footage with and without the housing at a fixed camera angle and lighting level.
- [ ] Label the 40 clips in `notes/active-review/`, picked for likely feeding, grooming and movement, then rerun the [paired comparison](detector-log.md#training-on-the-40-night-clips).
- [ ] Review the provisional [December 20 boxes](detector-log.md#dim-and-tray-on-december-20-utc), starting with frames 15 and 35.

### Current state

- `ssh rabbit` runs the live camera under `/opt/bunny-tracker` with `bunnycam-*` services.
- [Private preview](pipeline.md#optional-rabbit-boxes) runs YOLO11n at 512 px, up to 5 FPS.
- The deployed `server/models/rabbit.onnx` matches `notes/detector/tray.onnx`. Both are git-ignored.
- `HOLDOUT_CUTOFF` on the Pi is `2026-12-23`. Clips from that UTC date on are holdout and stay out of training and tuning.
- The Pi runs the crop model from `notes/crop-candidate/`, [live since December 22](detector-log.md#crop-model-live-on-december-22). It predicts six states, since `rearing` is label-only.
- Hourly activity totals [count time without a rabbit separately](detector-log.md#empty-frames-counted-as-behavior-december-23) since 00:32 UTC on December 24. Earlier hours count empty frames as behavior, so December 25 is the first full day for the activity baseline.
- Tracking and behavior alerts are still off. `AGENT_INTEREST_THRESHOLD=101` in the Pi's env file also stops the model from saving clips or suggesting labels, which would bias the holdout.
- On December 22 the Pi had 305 behavior labels, 40 out-of-view clips and one unlabeled clip. 29 of the behavior labels are on imported clips.
- `notes/rabbit-collection/` holds 112 excerpts across three galleries, 29 of them labeled on the Pi. Training skips imported clips.

### Working on the detector

- For a fresh comparison, check the Pi's holdout cutoff first. Only December 21 and 22 UTC are unsampled and outside the holdout. Run `compare_day.py` with that date and label the extracted frames before running the [preview scorer](pipeline.md#compare-preview-detectors).
- Run `ssh desktop`, then `cd ~/.cache/burrowd/detector` for the RTX 3060 training environment and runs `hires/` and `revised512/` under `runs/`.

## The goal

A daily check on whether the rabbits ate and moved as usual, with a prompt
alert when they didn't. Sections are in the order I'd do them. Work under
Later waits until the daily check runs, since none of it blocks it.

## 1. Run the rabbit crop live

The crop raised macro-F1 from 0.38 to 0.48 with the backbone the agent already
runs. See the [December 22 results](detector-log.md#live-capable-rabbit-crop-december-22).

- [x] Generate rabbit-centered training clips with a rule that uses only past frames.
- [x] Confirm the gain with the real GRU by running `crossval --views full crop`.
- [x] Give the agent 640x360 frames for the crop and keep 224x224 for motion.
- [x] Port the detector and `RabbitCrop` to C++ and check them against Python on saved frames.
- [x] Measure [Pi CPU and temperature](detector-log.md#pi-load-at-1-fps) with the detector at 1 FPS while recording.
- [x] Ship logistic regression instead of the GRU. On the crop it scores [0.489 against 0.468](detector-log.md#the-same-crop-with-the-gru).
- [x] Allow crop models through training, export and promotion.

## 2. Find what limits accuracy

Hopping and grooming recall are near 0.3. Higher resolution, DINOv2 and
movement features did not measurably help, so check the labels next.

- [ ] Run the [blind 25% re-code](ethogram.md#reliability-protocol). If hopping, running and grooming change between passes, tighten their definitions before labeling more.
- [ ] Label more grooming, locomotion and night feeding clips from different days. At night the model [missed all three meals and was right on 4 of 10 grooming predictions](detector-log.md#night-predictions-against-blind-labels-december-23).
- [ ] Implement active learning and track labeling time.
- [x] Report macro-F1, [per-class recall and confusion matrices](detector-log.md#confusions-and-alert-threshold).

## 3. Learn the daily routine

Feeding and lying are the best recognized states, and zone visits work without
the behavior model.

- [x] Log [hourly activity totals](pipeline.md#hourly-activity-log) that survive clip deletion.
- [x] Compare each day's activity with [the same hours on earlier days](pipeline.md#daily-routine). It needs five days of corrected totals.
- [x] Count [zone visits on holdout clips](pipeline.md#daily-heatmaps) with the clips hidden.
- [x] Compare zone visits with [the same hours on earlier days](pipeline.md#daily-summary-email).
- [x] Skip activity comparisons when observation coverage is low.
- [ ] Highlight changes with supporting clips. Clips from December 23 on are holdout and stay hidden, so this waits for the final evaluation.
- [x] Build a [daily summary email](pipeline.md#daily-summary-email) of feeding, activity, zone visits and time not observed.
- [x] Install the daily summary timer on the Pi.
- [ ] Check the first daily summary emails.
- [ ] Run a 24-hour water bowl load cell trial.
- [ ] Match visits to weight changes and check for spills, refills and drift.

## 4. Validate alerts on the running Pi

Start with missed feeding and long inactivity. Leave hopping, running and
grooming out of alerts until their recall improves.

- [ ] Suppress inactivity alerts during monitoring gaps.
- [ ] Compare activity alerts with six-state behavior alerts.
- [x] Calibrate the alert threshold on [out-of-fold predictions](detector-log.md#confusions-and-alert-threshold). 40 separates best, but the Pi stays at 101 during the holdout.
- [ ] Recheck alert streaks, since a promoted model samples every 1 s instead of 1.5 s. The Pi's motion streak is now 4, which spans the same 3 s.
- [x] Replace int8 with [fp32](detector-log.md#int8-against-fp32-on-the-pi), which costs 9 ms more per frame on the Pi.
- [ ] Test recording continuity and model rollback with email disabled.
- [ ] Measure missed events, false alerts per day and notification delay.
- [ ] Evaluate the frozen model and alert policy once on the temporal holdout.
- [ ] Pass the [promotion checks](pipeline.md) before enabling alerts.

## Later

### Recognize individual rabbits

First in line after the daily check, because a summary for the group can hide
one rabbit that stopped eating.

- [ ] Collect labeled examples of each rabbit.
- [ ] Compare appearance embeddings with tracking alone.
- [ ] Test identity recovery after crossings and occlusions.
- [ ] Flag uncertain identities for owner correction.
- [ ] Measure identity switches and time unassigned.

### Turn detections into tracking

- [ ] Integrate ByteTrack if longer tests show a benefit.
- [ ] Save timestamped trajectories.
- [ ] Draw movement trails.
- [ ] Measure track breaks on longer recordings.

### Recognize short events and social behavior

- [ ] Annotate binkies, yawns and scratching as separate events.
- [ ] Compare pose keypoints with tracked crops.
- [ ] Identify shared resting, grooming and chasing.
- [ ] Add event review and correction to the timeline.
- [ ] Measure missed events and false detections per hour.

### Compare models again

Worth repeating once there are more labels.

- [ ] Benchmark DINOv3 against MobileNetV4 on the same folds.
- [ ] Compare logistic regression, MLP and GRU classifiers.

### Test generalization beyond one room

The first 29 outside clips made no measurable difference to home accuracy, so
outside footage is only for testing other rooms and rabbits.

- [ ] Request access to the [annotated rearing videos](https://pmc.ncbi.nlm.nih.gov/articles/PMC11832728/).
- [ ] Import permitted online videos from URLs or local files.
- [ ] Save the source URL, video ID, timestamps and usage permissions.
- [ ] Deduplicate clips and keep each source video in one split.
- [ ] Review candidate clips against the [ethogram](ethogram.md) before labeling.
- [ ] Run Grounding DINO on external footage.
- [ ] Review proposed boxes in CVAT.
- [ ] Compare training with and without external footage.
- [ ] Group clips by source and test on unseen rabbits and rooms.
- [ ] Measure labeling effort for a new camera setup.
- [ ] Reserve fresh footage for future evaluations.
- [ ] Release reproducible benchmarks and privacy-reviewed examples.

## Finished

### Detector and capture rollout

- [x] Compare `tray.onnx` and `hires.onnx` on December 19 UTC at the live 0.15 threshold.
- [x] Deploy `tray.onnx` and check the private preview with boxes enabled.
- [x] Review the rear-tray boxes independently and rescore with the ambiguous infrared frame excluded.
- [x] Add overlapping rabbits from training dates and retest ByteTrack.
- [x] Add dim scenes with similar objects at the frame edge from training dates.
- [x] Compare `dim.onnx` and `tray.onnx` on a fresh UTC date outside the behavior holdout. Reserve new crossings for testing. Clips 11 and 18 have informed tuning.
- [x] Deploy motion-triggered segment capture and [15-minute sampling](../agent/README.md#collect-quiet-periods).

### Make data collection smarter

- [x] Add periodic recording alongside motion capture.
- [x] Reserve a [temporal holdout](ethogram.md#prospective-temporal-holdout) from December 23 UTC.
- [x] Match frame sampling across training, evaluation and live inference.
- [x] Queue the active segment on motion and reject zero-byte uploads.
- [x] Extract and cache DINOv2 embeddings.
- [x] Add similarity search to Label Studio.
- [x] Add bulk labeling and diverse clip selection.

### Collect outside footage alongside local recordings

- [x] Keep the temporal holdout exclusive to local camera footage.
- [x] Review the [Ghent rabbit dataset](https://zenodo.org/records/7248029) for bounding boxes and keypoints.

### Put boxes around the rabbits

- [x] Run Grounding DINO on 96 home-camera frames and review proposals.
- [x] Train a lightweight rabbit detector.
- [x] Measure precision and recall on separate recording sessions.
- [x] Export to ONNX and verify detection accuracy.
- [x] Benchmark on the Pi while recording.
- [x] Draw live bounding boxes on the private dashboard.

### Turn detections into tracking

- [x] Compare ByteTrack with detection alone on short continuous clips.
- [x] Add configurable room zones for offline analysis.
- [x] Estimate shared zone visits and observed time in short clips.
- [x] Check entry and exit timing on separate clips with movement between zones.
- [x] Review more short passes near the bowl, including people and the cat, before filtering visits.
- [x] Draw zones and view a heatmap of offline samples on the private camera page.
- [x] Save zones and calculate daily heatmaps and visit counts from recordings.
- [x] Link daily zone visits to their start times in recordings.
- [x] Save and clear per-visit reviews on the private heatmap.
- [x] Compare seven days of zone occupancy against sampled time and clip coverage.
- [x] Filter reviews by status and flag clips where the detector missed every visit to a zone.
- [x] Score missed, extra, split and merged visits against reviewed intervals.

### Improve behavior recognition

- [x] Benchmark DINOv2 against MobileNetV4 on the same folds.
- [x] Test movement features from the followed box.

### Detect gaps in monitoring

- [x] Warn the owner about repeated frames, low detail and large view changes.
- [x] Detect stale predictions independently of label changes.
- [x] Pause zone tracking when the camera moves.
- [x] Show camera outages and time out of view separately.
