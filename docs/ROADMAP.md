# Burrowd roadmap

## Resume here (2026-12-21)

- [x] Compare `tray.onnx` and `hires.onnx` on December 19 UTC at the live 0.15 threshold.
- [x] Deploy `tray.onnx` and check the private preview with boxes enabled.
- [ ] Compare night footage with and without the housing at a fixed camera angle and lighting level.
- [x] Review the rear-tray boxes independently and rescore with the ambiguous infrared frame excluded.
- [x] Add overlapping rabbits from training dates and retest ByteTrack.
- [x] Add dim scenes with similar objects at the frame edge from training dates.
- [x] Compare `dim.onnx` and `tray.onnx` on a fresh UTC date outside the behavior holdout. Reserve new crossings for testing. Clips 11 and 18 have informed tuning.
- [x] Deploy motion-triggered segment capture and [15-minute sampling](../agent/README.md#collect-quiet-periods). At 14:45 PST the Pi saved the first scheduled clip with zero motion. It decoded to 180 frames in 12 seconds at 640 × 360.

### Dim and tray on December 20 UTC

Keep `tray.onnx` live. On 50 fresh frames `dim.onnx` matched one more
rabbit and produced one more false positive at 0.15 confidence.

| Sample in UTC order | Frames | Tray matches | Tray false positives | Dim matches | Dim false positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clear view before 05:20 | 11 | 6/6 | 0 | 6/6 | 0 |
| Infrared haze | 17 | 22/27 | 0 | 23/27 | 0 |
| Lights on | 22 | 12/17 | 4 | 12/17 | 5 |
| Total | 50 | 40/50 | 4 | 41/50 | 5 |

The script sampled 50 of 130 recordings evenly in time. I labeled the
frames before running either model. The boxes are provisional and need a
second review. Frames 15 and 35 have rabbits whose outlines are unclear.
Without them tray matched 39/46 and dim 40/46.

Neither model found both rabbits in the four frames where they overlap
(11, 29, 30 and 31). Both missed the rear-tray rabbit in frames 15, 26 and
27. Tray marked a white bowl beside the fence as a rabbit in frames 38
through 40. Dim ignored that bowl. Its false positives were extra boxes on
or beside real rabbits. Keep these frames out of training.

For the frame-by-frame breakdown, run this from `notes/detector/`. Substitute
`tray` for the baseline.

```sh
PYTHONPATH=../../server ../../server/.venv/bin/python clean/check20.py dim
```

### Camera checks and spatial tools

The [camera health checks](pipeline.md#check-camera-health), zone editor
and heatmap went live on the Pi at 21:17 UTC on December 19. The server
reported 16.5 detail and decoded five private preview frames with boxes
enabled. The capture agent kept its PID. The detector remains `tray.onnx`.
The rollout included the pending Label Studio fixes from `e4e05da`.

The heatmap check used 17 periodic clips between 17:17 and 21:17 UTC.
The browser loaded 1,020 samples. The detector reported rabbits in 240
samples across four clips. Three showed rear-tray occupancy and one
showed a rabbit on the rug. The 204 seconds of sampled footage cannot
establish how long the rabbits spent in each zone over the four hours.

The low-detail cutoff flagged the 22 hazy December 19 frames
and none of the other 28 frames in that sample. These frames informed
the cutoff. Two of 23 older validation frames also fell below it.
Low detail alone cannot identify glare.

### Bowl area review (December 19 UTC)

The Pi reported 22 bowl visits and 169.0 sampled seconds in 112 clips
through 23:32 UTC. This review used the saved rectangle
`[0.23, 0.46, 0.36, 0.63]`. The earlier timing check below used a wider
rectangle. I checked the first, middle and last detected samples of each
visit. A rabbit was visible in the bowl area in 21 visits. The remaining
visit at 05:08:13 was a person's foot. No reviewed visit showed only the
cat in the zone. Reviewing positive clips cannot measure missed visits.

Three visits had just two positive samples. Dropping them would remove
the foot and real passes at 05:06:37 and 14:47:01. Moving the right edge
from 0.36 to 0.35 reduced observed time to 113.8 seconds. Four clips lost
all visits and the remaining 18 produced 20 visits. Keep the current
rectangle and minimum of two detections until more examples are available.

Six periodic clips from 08:46 to 10:16 each showed a rabbit resting
beside the bowl for all 12 sampled seconds. The gaps hide whether the
rabbit left and returned. These counts cannot establish feeding frequency.

### Visit matching on December 19 UTC

The [offline scorer](pipeline.md#score-zone-visits-against-reviewed-clips)
matched all eight provisional visits in 11 motion clips for both models.
Each model matched six bowl visits and two rear-tray visits. Tray produced
one extra bowl visit and dim produced two. Neither model split or merged
a visit in this sample.

This check reused the eight clips and wider bowl rectangle from the timing
check below. I reviewed three more clips at 5 FPS before scoring them.
The bowl area was occupied throughout 17:03:49. I saw no visits in either
zone at 05:19:25 or 20:10:50. These clips were selected for visibility
and do not establish recall during obstruction or camera movement.

To repeat the comparison from `server/`, run

```sh
d=../notes/detector/zones
.venv/bin/python -m scripts.score_visits "$d/motion-reference.json" "$d/tray-reviewed.jsonl" "$d/dim-reviewed.jsonl"
```

### Zone entry and exit timing (December 19)

Both models found all seven provisional visits in the first eight motion
recordings on December 19 UTC (04:54:01 through 05:08:13). The review used
the [tray and bowl rectangles](pipeline.md#estimate-zone-visits-offline)
at 5 FPS. Five entries and three exits fell inside the clips. The timing
errors below exclude boundaries cut off by the start or end of a recording.

| Detector at 0.15 | Visits found | False visits | Mean absolute entry error | Mean absolute exit error |
| --- | ---: | ---: | ---: | ---: |
| Tray | 7/7 | 1 | 0.12 s | 0.07 s |
| Dim | 7/7 | 2 | 0.08 s | 0.07 s |

The largest error was a 0.4 s late tray entry with the deployed detector
at 05:00:37. The sample is small and a single frame spans 0.2 s. Both
models counted a person's foot near the bowl for 0.4 s at 05:08:13.
Dim also counted the cat's paws for 1.2 s at 05:07:49. The shortest real
pass produced only 0.4 s of detections with either model.

Requiring one detection at confidence 0.50 per visit removed the cat
but kept the foot (peak confidence 0.71 for tray and 0.72 for dim).
Requiring one box at least as large as the smallest training box in
the bowl area removed both false visits for dim. Tray still counted the
foot. Both models retained the seven real visits. The same clips informed
this check, so keep both filters off. In the rear tray, seven of 16 reviewed
December 18 boxes were smaller than the smallest training example there.

A separate check of eight December 18 clips showed a tradeoff. In clip 53,
tray split one continuous rear-tray visit into three and observed 8.4 s.
Dim kept it together and observed 11.8 s. In clip 60, dim split a bowl
visit during a partial obstruction. Tray kept it together.

From `notes/detector/`, run `../../server/.venv/bin/python zones/results.py`
to compare saved detections with `zones/reference.json`. The reference
uses zero-based bins and exclusive ends in `zones/motion.list` order.
Run `zones/filter.py` with the same interpreter for visit sizes and scores.

### Offline zones and tracking (December 19)

The [zone script](pipeline.md#estimate-zone-visits-offline) measures shared
occupancy independently of track IDs. Both detectors found 12 seconds of
rear-tray occupancy in the 01:00 and 17:47 UTC clips and 12 seconds near
the bowl in the 03:15 clip. These three December 19 clips show steady
occupancy. They do not test entry and exit timing.

On clip 54, dim found the sofa occupied in 10 of the first 15 samples.
Joining short detection gaps kept the three-second visit together and
counted two seconds of observed occupancy. The provisional boxes put a
rabbit in the bed rectangle for the final 1.6 seconds. Video review shows
it rearing beside the bed, so a box alone cannot establish bed use.
A synthetic video gap split visits even when both adjacent frames had
detections. Keep the prototype offline.

Two of the six ID changes with dim and modified ByteTrack followed long
misses in clips 11 and 13. Four occurred in clip 54. The following changes
apply to the modified tracker on the same five clips at 5 FPS. The lower
threshold lets detections from 0.15 instead of 0.25 use center distance.
Disabling score fusion removes the confidence penalty from IoU matching.

| Association change | Matches / 470 | False positives | ID changes |
| --- | ---: | ---: | ---: |
| None | 384 | 17 | 6 |
| Lower threshold | 393 | 19 | 5 |
| Disable score fusion | 392 | 23 | 5 |
| Both | 394 | 24 | 4 |

With tray, the combined change increased ID changes from one to four.
Keep tracking disabled. Local files under `notes/detector/zones/` include
`trace.py`, `ablate.py`, `assoc.py`, `model.metrics` and `tray.metrics`.

### December 19 dim scenes

The dim model eliminated the lower-right detection in all 40 frames of
clip 18. It found both rabbits in 26 of 35 frames of clip 13, up from one
with tray. Clip 54 still needs review. Dim produced 11 false positives
there, up from three. Keep tracking off. Modified ByteTrack changed IDs
six times with dim and once with tray.

| Five clips at 5 FPS | Matches / 470 | Both rabbits / 235 | False positives |
| --- | ---: | ---: | ---: |
| Tray | 356 | 139 | 104 |
| Cross | 381 | 150 | 120 |
| Dim | 403 | 171 | 37 |
| Dim with initial ByteTrack | 382 | 154 | 22 |
| Dim with modified ByteTrack | 384 | 156 | 17 |

Re-encoding the recorded frames at the preview's JPEG quality (`-q:v 5`)
gave 362 matches and 99 false positives for tray versus 402 and 38 for dim.
This checks compression sensitivity using the same footage.

| Reviewed stills at 0.15 | Tray matches | Tray false positives | Dim matches | Dim false positives |
| --- | ---: | ---: | ---: | ---: |
| Original test | 13/14 | 1 | 13/14 | 2 |
| 17 extra clips | 16/22 | 3 | 18/22 | 2 |
| December 18 | 54/58 | 12 | 55/58 | 7 |
| December 19 | 57/70 | 6 | 62/70 | 5 |

The 65-epoch RTX 3060 run added 12 frames with 18 boxes from training
dates for 166 frames and 223 boxes total. The Pi benchmark ran while the
camera agent was active. Median and p95 were 148 and 153 ms for dim versus
149 and 156 ms for tray. All 75 timed frames per model finished within
200 ms. The Pi still serves tray.

Use the [preview scorer](pipeline.md#compare-preview-detectors) with
`dim.onnx` for stills. From `notes/detector/`, run
`PYTHONPATH=. ../../server/.venv/bin/python cross/eval.py dim/model`
for the saved sequences. The desktop run is
`~/.cache/burrowd/detector/runs/dim512/`.

### December 19 overlap training

Keep `tray.onnx` live and tracking off. At 0.15 confidence the new detector
found both rabbits in 11 more frames but produced 16 more false positives.
It detected an object at the lower-right edge in all 40 frames of clip 18.
Both rabbits were on the left. Modified ByteTrack kept that false track.

| Five clips at 5 FPS | Matches / 470 | Both rabbits / 235 | False positives | ID changes |
| --- | ---: | ---: | ---: | ---: |
| Tray at 0.15 | 356 | 139 | 104 | N/A |
| Cross at 0.15 | 381 | 150 | 120 | N/A |
| Cross at 0.50 | 355 | 125 | 65 | N/A |
| Tray with modified ByteTrack | 354 | 126 | 23 | 1 |
| Cross with modified ByteTrack | 361 | 129 | 73 | 5 |
| Cross with initial ByteTrack | 363 | 131 | 83 | 7 |

The 0.50 cutoff gave the best F1 in the cross model's validation sweep.
On the December 19 sample it matched 57/70 with 3 false positives, against
62/70 with 8 at 0.15. On the 17 clips from five older test dates, cross
matched 16/22 at both thresholds with 5 and 7 false positives respectively.
Tray matched 16/22 with 3. These are repeat comparisons on reviewed footage.

The RTX 3060 run added 16 frames from 15 clips across nine training dates.
It used 154 training frames with 205 boxes, the same 23 validation frames
and 65 epochs at 512 px. The desktop run is in
`~/.cache/burrowd/detector/runs/cross512/`. On the laptop, run
`PYTHONPATH=. ../../server/.venv/bin/python cross/eval.py cross/candidate`
from `notes/detector/` to rescore the saved sequences. Substitute
`cross/tray` for the baseline. The frame list and boxes are in
`cross/list` and `cross/add.py`.

### December 19 deployment

At 20:10 UTC the Pi switched to `tray.onnx` at 0.15 confidence. Only
`bunnycam-server` restarted. The authenticated preview decoded five frames
with boxes enabled and the camera agent kept its PID. The installer backed
up the previous `rabbit.onnx` under `/var/backups/burrowd-tray.*/` on the Pi.
The 20:17 UTC periodic clip decoded to 180 frames at 640 × 360 and 15 FPS.

### December 19 detector comparison

At 0.15 confidence, the tray model matched nine more rabbits and produced
24 fewer false positives. Precision rose from 62% to 90% and recall from
69% to 81%. Each prediction could match one provisional box at IoU ≥ 0.50.

| Sample in UTC order | Frames | Hires matches | Hires false positives | Tray matches | Tray false positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before the camera shifted | 18 | 21/27 | 21 | 24/27 | 3 |
| Shifted view with infrared glare | 22 | 24/37 | 5 | 29/37 | 2 |
| After the glare cleared | 10 | 3/6 | 4 | 4/6 | 1 |
| Total | 50 | 48/70 | 30 | 57/70 | 6 |

The sampling script selected 50 evenly spaced entries from 94 recordings
in time order, spanning 00:00 to 20:02 UTC. The sample includes 44 periodic
clips. The review marked visible rabbits three seconds into each clip before
either detector ran. Several scenes repeat. The tray model still missed one rabbit in
each of frames 32 through 34 where the rabbits overlap. Keep December 19
out of training and any prospective behavior holdout.

### Label Studio

The Pi serves the new dashboard. Similar and diverse searches passed against
the live recordings. The browser test applied a batch to two local copies.
No production labels changed during verification.

The RTX 3060 indexed 293 recordings before December 18 UTC, including 48
unlabeled clips at extraction. The [indexing guide](pipeline.md#visual-search-in-label-studio)
covers updates. The index excludes newer footage for detector evaluation.
The behavior holdout cutoff is still unset on the Pi.

### Tracking follow-up

In clip 11, the first rabbit last matched at frame 2 and returned under a
new ID at frame 35 (zero-based). Increasing the track buffer from 5 to 40
frames left all five clips' scores unchanged. Raising the detector's NMS
IoU threshold from 0.50 to 0.70 at 0.15 confidence reduced matches from
51 to 50 out of 80 and increased false positives from 11 to 22 in clip 11.
Keep the current NMS setting.

A jump produced one missed detection at 5 FPS. ByteTrack failed to associate
the returning rabbit for another six frames. Raising the minimum score for a
new track to 0.50 removed the persistent false track at the left edge of clip
64. The modified tracker used center distance during initial association for detections within two frames
and used the measured box when the smoothed box overlapped it by less than
0.50 IoU. This kept the jumping rabbit's ID in clip 54.

| Five clips at 5 FPS | Matches out of 470 | False positives | Gaps | ID changes |
| --- | ---: | ---: | ---: | ---: |
| Detector alone | 356 | 104 | 15 | N/A |
| Initial ByteTrack | 351 | 74 | 17 | 2 |
| Modified ByteTrack | 354 | 23 | 17 | 1 |

At a 0.50 new-track threshold alone, ByteTrack scored 346 matches and 26
false positives. Adding center distance gave 350 and 27. Using the measured
box for large discrepancies gave the final 354 and 23. The detector row
uses a 0.15 cutoff. Both trackers can associate detections down to 0.10.
Zero ID changes can hide a complete miss. Neither tracker matched the
second rabbit in any of the 35 scored frames of clip 13.

The three extra overlap sequences were from August 30 and September 6. The
review used interpolated boxes and omitted the first five frames of clip 13
before the second rabbit entered. These results include the two tuning clips.
On the three extra clips the modification lost four matches without reducing
false positives. Keep tracking offline.

Local files in `notes/detector/` include `locate.list`, `cut.py`, `bridge.py`,
`hybrid.py` and `hybrid.track`. Run `trials.py hybrid.track` and
`hybrideval.py` with the server runtime Python to rescore. Run
`PYTHONPATH=. ../../server/.venv/bin/python reviews/ablation.py` for
per-rabbit matches and `reviews/nms.py` the same way for the clip 11 test.

### Continuous tracking pilot

Two 12-second December 18 clips have provisional identity labels at 5 FPS.
The review covered all 120 sampled frames after keyframe interpolation.
Both runs used `tray.onnx` at 0.15 confidence. ByteTrack also used detections
down to 0.10 for association. Each rabbit could match one box at IoU ≥ 0.50.

| Clip | Method | Matches | False positives | Gaps | ID changes |
| --- | --- | ---: | ---: | ---: | ---: |
| 54, jump and overlap | Detector | 98/120 | 3 | 6 | N/A |
| 54, jump and overlap | ByteTrack | 86/120 | 5 | 8 | 1 |
| 64, mostly separated | Detector | 120/120 | 60 | 0 | N/A |
| 64, mostly separated | ByteTrack | 120/120 | 48 | 0 | 0 |

A gap is a run of misses between matches for the same rabbit. In clip 54,
the jumping rabbit went unmatched for seven frames and returned with a new
ID. That counts as an ID change, even without a swap between rabbits.
Keep tracking off. These two clips are a diagnostic sample.

On the laptop, run `../../server/.venv/bin/python continuity.py` from
`notes/detector/` to rescore `all.seq` and `all.track` against `dense.json`.
`full.py` generates sequences from `fresh/list`. The desktop runs
`PYTHONPATH=trackdeps .venv/bin/python bytetrack.py .15` on those sequences
via standard input in `~/.cache/burrowd/detector`.

### Rear-tray retraining (2026-12-18)

An independent model reviewed the crops before seeing the boxes.
It flagged the outline in infrared frame 74 and three daylight boxes.
Adjacent frames confirm movement in the tray but leave the body outline
unclear. Excluding frame 74 and adjusting boxes 86, 89 and 91 in a temporary
copy gave 34/56 matches for the deployed model and 53/56 for the tray model
at 0.15. The original scores below are unchanged. Frames 83 through 95
repeat the same scene. See `notes/detector/reviews/sensitivity.py`.

Added 34 frames from training dates, including partly hidden rabbits, empty beds,
plush toys and the cat. The RTX 3060 run used 138 training frames with 173 boxes
and 23 validation frames. The Pi ran `hires.onnx` during this comparison.

| Evaluation at 0.50 IoU | Confidence | Matches | False positives | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 new clips, deployed | 0.15 | 16/22 | 6 | 73% | 73% |
| 17 new clips, tray | 0.15 | 16/22 | 3 | 84% | 73% |
| 17 new clips, tray | 0.60 | 15/22 | 2 | 88% | 68% |
| December 18, deployed | 0.15 | 35/58 | 39 | 47% | 60% |
| December 18, tray | 0.15 | 54/58 | 12 | 82% | 93% |

The 17 clips came from five existing test dates. The best validation F1 in the
threshold sweep was at 0.60. Comparing at the live threshold preserved recall
on the new clips. On the previously reviewed December 18 frames, the tray model
matched 13 of 14 rear-tray boxes at 0.15. Those frames informed the training
priorities, so use a fresh date for the deployment decision.

### Earlier December 18 detector review

Joe verified **Show boxes** on the signed-in camera page. Reviewing the original
10 misses and 3 false detections exposed labels on a cat, a plush toy and a bowl,
plus missing and duplicate boxes. With revised labels on those 15 frames, the
deployed detector matched 13 of 14 rabbits in 17 predictions. The earlier 58%
recall estimate used 24 provisional boxes.

The new run used 104 training and 23 validation frames, including dim scenes,
occlusions and both rabbits. Dates are disjoint across splits. At 0.30 confidence
the candidate matched 23 of 25 validation boxes in 27 predictions.

On December 18 UTC, we scored one frame three seconds into each of 50 recordings
against 58 provisional boxes at IoU ≥ 0.50. Nearby recordings repeat some scenes.

| Detector | Confidence | Matches | False positives | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deployed | 0.15 | 35 | 39 | 47% | 60% |
| Candidate | 0.30 | 45 | 29 | 61% | 78% |
| Candidate with ByteTrack | 0.30 | 44 | 28 | 61% | 76% |

ByteTrack processed 16 frames per recording at 5 FPS. Only the last frame was
scored. It removed one false positive and lost one match. Keep tracking off.

### Current baseline

- `ssh rabbit` runs the live camera under `/opt/bunny-tracker` with `bunnycam-*` services.
- [Private preview](pipeline.md#optional-rabbit-boxes) runs YOLO11n at 512 px, up to 5 FPS.
- With capture running at 0.15 detector confidence, both models took 148 ms median. P95 was 156 ms for hires and 154 ms for the tray model. All 75 timed frames per model finished within 200 ms.
- Tracking and behavior alerts are still off. No seven-state model has been promoted.
- All 52 agent tests and 20 server tests passed. The separate decoder parity check passed at 8 and 16 samples on five Pi clips, including the first scheduled recording.

### Where to resume

- In `notes/detector/`, run `../../server/.venv/bin/python compare_day.py 2026-12-19 --score` to rescore the fixed sample. The output lists matches, predictions and reference boxes. Run `PYTHONPATH=../../server ../../server/.venv/bin/python clean/check19.py` for the breakdown using the live inference code. Frame numbers start at zero in `clean/2026-12-19.list`.
- For a fresh comparison, check the Pi's holdout cutoff first. Use an unsampled UTC date after December 20 outside the holdout. Run `compare_day.py` with that date and label the extracted frames before running the [preview scorer](pipeline.md#compare-preview-detectors).
- In `notes/detector/`, run `../../server/.venv/bin/python report3.py 0.15` to compare all three models. `round3/` holds the new labels, clip list and Pi benchmark logs. The desktop run is `~/.cache/burrowd/detector/runs/tray512/`.
- On the laptop, `notes/detector/` holds the original `local/` split and revised `clean/` split. Run `../../server/.venv/bin/python clean_score.py dec18 hires.onnx revised.onnx` there to rescore.
- Run `ssh desktop`, then `cd ~/.cache/burrowd/detector` for the RTX 3060 training environment and runs `hires/` and `revised512/` under `runs/`.
- The deployed `server/models/rabbit.onnx` matches `notes/detector/tray.onnx`. Both are git-ignored.
- The Pi's last inventory had 212 behavior labels, 33 out-of-view clips and 78 unlabeled clips.
- `notes/rabbit-collection/` holds 112 unlabeled excerpts across three galleries. Keep them out of local evaluation.

## Make data collection smarter

- [ ] Match frame sampling across training, evaluation and live inference.
- [x] Add periodic recording alongside motion capture.
- [x] Queue the active segment on motion and reject zero-byte uploads.
- [ ] Reserve a [temporal holdout](ethogram.md#prospective-temporal-holdout) before indexing.
- [x] Extract and cache DINOv2 embeddings.
- [x] Add similarity search to Label Studio.
- [x] Add bulk labeling and diverse clip selection.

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

- [x] Compare ByteTrack with detection alone on short continuous clips.
- [ ] Integrate ByteTrack if longer tests show a benefit.
- [ ] Save timestamped trajectories.
- [ ] Draw movement trails.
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
- [ ] Measure track breaks on longer recordings.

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

- [x] Warn the owner about repeated frames, low detail and large view changes.
- [x] Detect stale predictions independently of label changes.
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
