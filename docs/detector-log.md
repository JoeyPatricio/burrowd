# Detector and camera log

Results and rollout notes behind the [roadmap](ROADMAP.md), newest first.
Scripts and labels under `notes/detector/` are local and git-ignored.

## Night predictions against blind labels (December 23)

The live crop model matched 23 of 40 overnight clips. Joe labeled them without
seeing predictions. They are a random sample of the 63 clips from 05:00 to 14:59
UTC on December 19 and 20 that were unlabeled when the model was trained.

| State | Clips | Found by the model | Right when predicted | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Sitting | 16 | 12 | 12 of 15 | 0.55 to 0.93 |
| Lying | 11 | 7 | 7 of 14 | 0.27 to 0.73 |
| Grooming | 7 | 4 | 4 of 10 | 0.17 to 0.69 |
| Feeding | 3 | 0 | 0 of 1 | 0.00 to 0.79 |
| Hopping | 3 | 0 | none predicted | |

- The six wrong grooming predictions were two each of feeding, hopping and
  lying. Grooming stays out of the daily comparisons.
- The model missed all three night meals, calling two grooming and one sitting.
  Three clips are too few for a rate, but night feeding totals may run low.
- Intervals cover how often a prediction is right. They treat clips as
  independent, though some are minutes apart.

Run `.venv-train/bin/python ../notes/night-review/score.py` from `server/` to
rescore.

### Training on the 40 night clips

Adding them made no measurable difference, so the live model stays. Both rows
use the same folds and scored clips, with ten repeats of 5-fold cross-validation
and the live model's logistic regression at `C` 0.01. Intervals resample
recording hours.

| Scored on | Without | With | Change | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| All 303 clips | 0.490 | 0.497 | +0.006 | -0.010 to 0.023 |
| 176 clips from 05:00 to 14:59 UTC | 0.458 | 0.459 | +0.002 | -0.025 to 0.025 |

Night feeding is weak with or without them. The model finds about a third of
the 10 labeled night meals, against two thirds of all 52 meals. The labels and
script are in `notes/night-train/`. The clips are not in the Pi's `labels.json`.

## Empty frames counted as behavior (December 23)

The hourly activity log gave a state to every second, even with no rabbit in
view. The crop falls back to the full frame then, and the model still picks one
of its six states. A replay of the live model on the 192 periodic clips from
December 19 and 20 UTC shows how often:

| Clips | No detection in any frame | States given to those clips |
| --- | ---: | --- |
| 05:00 to 14:59 UTC | 0 of 80 | none |
| Rest of the day | 46 of 112 | 23 hopping, 16 lying, 7 feeding |

Both of those clips labeled out of view were called lying. The agent now reports
the share of frames with a rabbit in view, and the log keeps the rest of the
time in `unseen`. On a blank test feed all 72 logged seconds went there.
Looping a clip with a rabbit in it gave none.

## Live-capable rabbit crop (December 22)

Cropping around the rabbit raised macro-F1 on six states from 0.379 to 0.483
with MobileNetV4, the backbone the agent already runs. That is a gain of
0.104, with a 95% interval of 0.035 to 0.168 from resampling recording hours.

The earlier crop used the whole clip to place its box. This one uses only past
frames at 1 FPS, so the agent can run the same rule (`training/crop.py`).
Scores cover 263 home clips in 152 recording hours, with ten repeats of 5-fold
cross-validation and logistic regression on the mean and standard deviation of
eight embeddings. Rearing clips are left out of training and scoring, unlike
the table below.

| Input | Six-state F1 | Feeding | Lying | Sitting | Grooming | Hopping | Running |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV4, full frame | 0.379 | 0.43 | 0.54 | 0.44 | 0.29 | 0.31 | 0.25 |
| MobileNetV4, live crop | 0.483 | 0.70 | 0.69 | 0.47 | 0.30 | 0.27 | 0.49 |
| DINOv2, live crop | 0.488 | 0.64 | 0.76 | 0.53 | 0.37 | 0.26 | 0.36 |
| DINOv2, whole-clip crop | 0.480 | 0.64 | 0.72 | 0.55 | 0.35 | 0.27 | 0.35 |

Three other ideas made no measurable difference:

| Change | Difference in F1 | 95% interval |
| --- | ---: | ---: |
| DINOv2 instead of MobileNetV4, both cropped | +0.006 | -0.041 to 0.050 |
| 640x360 pixels instead of 320x180 | -0.009 | -0.049 to 0.024 |
| Adding the followed box's movement at 1 FPS | -0.008 | -0.028 to 0.012 |

- The resolution test shrank existing clips, so it can't show directly what
  recording at 1280x720 would do. It gives no reason to expect a gain.
- 98% of frames were cropped and 2 clips had no detection at all.
- `tray.onnx` may have trained on frames from these clips, so its boxes could
  be better here than on new footage.

### The same crop with the GRU

The gain holds with the GRU. Cropping raised its macro-F1 from 0.356 to 0.468,
a gain of 0.112 with a 95% interval of 0.055 to 0.169. The crop won on 23 of 25
folds. This is `crossval --views full crop` on the same 263 clips with five
repeats, using `tray.onnx`, the detector on the Pi.

| Model and input | Six-state F1 | Feeding | Lying | Sitting | Grooming | Hopping | Running |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GRU, full frame | 0.356 | 0.53 | 0.41 | 0.39 | 0.21 | 0.38 | 0.25 |
| GRU, live crop | 0.468 | 0.71 | 0.68 | 0.49 | 0.24 | 0.26 | 0.47 |
| Logistic regression, full frame | 0.369 | 0.51 | 0.50 | 0.51 | 0.28 | 0.20 | 0.23 |
| Logistic regression, live crop | 0.489 | 0.70 | 0.72 | 0.48 | 0.32 | 0.27 | 0.45 |

- The GRU scored 0.021 below logistic regression on the crop (interval -0.053
  to 0.010), so the pipeline now ships logistic regression. Gate G6 asks every
  model to beat it on full frames, and a GRU to beat it on the same view too.
- The laptop's `server/models/rabbit.onnx` was an older detector than the one
  on the Pi. Pass `--detector ../notes/detector/tray.onnx` or copy it over
  before extracting crops.
- The C++ port in `agent/src/crop.cpp` gave the same boxes, squares and crop
  pixels as Python on 216 saved frames from 24 clips, on x86. On the Pi, boxes
  differed by less than 0.0001 px and the squares and pixels were identical.
  The agent uses it once a crop model is promoted.

### Confusions and alert threshold

These come from the cross-validation behind the live crop model, logistic
regression on 263 clips. Counts are averages over five repeats.

| True state | Clips | Recall | Feeding | Grooming | Hopping | Running | Lying | Sitting |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Feeding | 49 | 0.70 | 34.4 | 1.0 | 5.8 | 0.8 | 4.6 | 2.4 |
| Grooming | 39 | 0.32 | 1.4 | 12.6 | 11.4 | 4.8 | 3.8 | 5.0 |
| Hopping | 44 | 0.27 | 3.2 | 6.8 | 12.0 | 11.2 | 4.8 | 6.0 |
| Running | 30 | 0.45 | 1.0 | 6.4 | 6.8 | 13.4 | 1.0 | 1.4 |
| Lying | 60 | 0.72 | 3.0 | 3.8 | 3.2 | 0.6 | 43.4 | 6.0 |
| Sitting | 41 | 0.48 | 4.8 | 5.0 | 1.8 | 1.6 | 8.2 | 19.6 |

Grooming is called hopping almost as often as it is called grooming.

`training.calibrate_gate` on the same predictions, counting feeding, grooming,
hopping and running as active:

| `AGENT_INTEREST_THRESHOLD` | Active clips caught | Resting clips flagged |
| ---: | ---: | ---: |
| 30 | 134/162 | 26/101 |
| 40 | 123/162 | 18/101 |
| 50 | 106/162 | 16/101 |
| 60 (default) | 85/162 | 14/101 |
| 70 | 57/162 | 7/101 |

A threshold of 40 separates them best. These are single clips, so they don't
cover the alert streak, the motion floor or false alerts per day. The Pi stays
at 101, since anything lower would bias the holdout.

### Crop model live on December 22

Installing the crop model stopped capture for about 2 s.
Over the first 107 s the agent logged 108 frames with no gap above 1.1 s. A
step took 162 ms at the median and 235 ms at most. The Pi used about 21% of its
four cores at 47.2 °C. On the same clip, ffmpeg used 34% of a core against 36%
before, so the added 640x360 output costs nothing measurable.

### Int8 against fp32 on the Pi

The agent now runs the fp32 backbone. A crop candidate trained on all 263 clips
had failed only G4, the gate on int8 accuracy loss, which is gone. These scores are on its own training clips, so only the gap
between the rows means anything.

| Backbone | Machine | Macro-F1 | Time per frame |
| --- | --- | ---: | ---: |
| fp32 | Pi 5 | 1.000 | 14.3 ms |
| int8 | Pi 5 | 0.803 | 5.5 ms |
| int8 | i7-8750H laptop | 0.594 | 3.7 ms |

- On the Pi, int8 and fp32 picked the same behavior for 81% of clips. The
  laptop's CPU saturates int8 products, so G4 looks worse there than on the Pi.
- fp32 costs 9 ms more per frame, out of a 1 s budget.
- With fp32 the candidate passes every gate. Nothing was promoted or copied to the live service.

### Pi load at 1 FPS

The Pi can run the crop while recording. A separate process ran the detector,
crop, int8 backbone and head once a second for five minutes beside the live
services.

| | Baseline, 60 s | With the crop model, 300 s |
| --- | ---: | ---: |
| Busy share of all four cores | 13% | 22% |
| Highest temperature | 47.7 °C | 48.8 °C |
| Agent frames logged | 40 of 40 | 200 of 200 |

- One step took 155 ms at the median and 191 ms at most, out of a 1 s budget.
  The detector and crop were 149 ms of that. It used 40% of one core.
- The agent logged no drops or errors, ffmpeg didn't restart and the Pi wasn't
  throttled.
- The Pi still ran the old capture arguments. The 640x360 output adds a second
  scale to ffmpeg, which hasn't been measured there.

## Behavior recognition with 100 more labels (December 22)

The new labels raised macro-F1 on six states from 0.41 to 0.47. That is a
gain of 0.058, with a 95% interval of 0.025 to 0.090 from resampling recording
hours. Grooming recall rose from 0.11 to 0.33. The model still isn't accurate
enough to promote.

This repeats the December 21 probe with the DINOv2 crop at 1 s spacing and ten
repeats. It scores 276 home clips from August 28 to December 22, in 152
recording hours. Each comparison uses the same folds and scored clips.

| Training clips | Six-state F1 | Feeding | Lying | Sitting | Grooming | Hopping | Running |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| December 21 labels, no rearing | 0.408 | 0.65 | 0.73 | 0.50 | 0.11 | 0.21 | 0.32 |
| All home labels, no rearing | 0.466 | 0.65 | 0.73 | 0.55 | 0.33 | 0.27 | 0.25 |
| All home labels, with rearing | 0.465 | 0.63 | 0.72 | 0.55 | 0.34 | 0.26 | 0.27 |
| All home and 29 imported, no rearing | 0.460 | 0.64 | 0.74 | 0.56 | 0.31 | 0.30 | 0.21 |

- Rearing has 13 clips and none of the 100 new labels. Its recall was 0.22.
  Dropping it changed the other six by 0.001. Seven-state F1 is 0.434, so the
  headline score rises when rearing goes even though the model is no better.
  Rearing is now label-only. Hopping and running stay separate.
- Without the class, rearing clips were mostly called hopping or running.
- Hopping and running are mostly confused with each other. Scored as one
  moving state, recall was 0.69 and five-state F1 was 0.59.
- The 29 imported clips made no measurable difference. The training cache and
  int8 calibration now skip imports, because their names don't identify the
  source video and folds could split one video.

## Behavior recognition probe (December 21)

The recognizer runs but is not accurate enough to promote. The current
MobileNetV4 full-frame features scored about 0.31 macro-F1 over seven
states. DINOv2 on a crop around the rabbit scored 0.40. On four groups
(moving, resting, feeding, other) that crop scored 0.60.

The probe used the 212 usable labels from August 28 to December 15 with
five repeats of 5-fold cross-validation grouped by recording hour. The
classifier was logistic regression over the mean and standard deviation
of eight frame embeddings.

| Features | Old sampling | 0.5 s apart | 1 s apart |
| --- | ---: | ---: | ---: |
| MobileNetV4, full frame | 0.298 | 0.315 | 0.307 |
| MobileNetV4, rabbit crop | 0.337 | 0.338 | 0.348 |
| DINOv2, full frame | 0.278 | 0.297 | 0.293 |
| DINOv2, rabbit crop | 0.383 | 0.402 | 0.402 |

Repeats varied by 0.01 to 0.03, so the sampling differences are mostly
noise. The old sampling trained on frames 0.5 to 0.8 s apart, scored on
frames 1.1 to 1.6 s apart and ran live at 1.5 s. All three now use 1 s.

More labels helped resting and feeding. They did not help the active
states, shown here as recall for the DINOv2 crop.

| Training clips | Macro-F1 | Feeding | Lying | Sitting | Grooming | Hopping | Running | Rearing |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 45 | 0.319 | 0.49 | 0.56 | 0.33 | 0.19 | 0.27 | 0.26 | 0.17 |
| 85 | 0.375 | 0.64 | 0.58 | 0.51 | 0.23 | 0.24 | 0.34 | 0.09 |
| 170 | 0.402 | 0.66 | 0.65 | 0.55 | 0.17 | 0.25 | 0.34 | 0.15 |

The crop follows the box nearest the center at clip onset, using
`tray.onnx`. Its training frames may overlap these clips, so the crops
could be better than on new footage. Most active clips last 8 s and most
resting clips last 12 s, so clip source may help the scores too.

## Dim and tray on December 20 UTC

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

## Camera checks and spatial tools

The [camera health checks](pipeline.md#check-camera-health), zone editor
and heatmap went live on the Pi at 21:17 UTC on December 19. The server
reported 16.5 detail and decoded five private preview frames with boxes
enabled. The capture agent kept its PID. The detector remains `tray.onnx`.
The rollout included the pending Label Studio fixes.

The heatmap check used 17 periodic clips between 17:17 and 21:17 UTC.
The browser loaded 1,020 samples. The detector reported rabbits in 240
samples across four clips. Three showed rear-tray occupancy and one
showed a rabbit on the rug. The 204 seconds of sampled footage cannot
establish how long the rabbits spent in each zone over the four hours.

The low-detail cutoff flagged the 22 hazy December 19 frames
and none of the other 28 frames in that sample. These frames informed
the cutoff. Two of 23 older validation frames also fell below it.
Low detail alone cannot identify glare.

## Bowl area review (December 19 UTC)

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

## Visit matching on December 19 UTC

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

## Zone entry and exit timing (December 19)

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

## Offline zones and tracking (December 19)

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

## December 19 dim scenes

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

## December 19 overlap training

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

## December 19 deployment

At 20:10 UTC the Pi switched to `tray.onnx` at 0.15 confidence. Only
`bunnycam-server` restarted. The authenticated preview decoded five frames
with boxes enabled and the camera agent kept its PID. The installer backed
up the previous `rabbit.onnx` under `/var/backups/burrowd-tray.*/` on the Pi.
The 20:17 UTC periodic clip decoded to 180 frames at 640 × 360 and 15 FPS.

## December 19 detector comparison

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

## Label Studio

The Pi serves the new dashboard. Similar and diverse searches passed against
the live recordings. The browser test applied a batch to two local copies.
No production labels changed during verification.

The RTX 3060 indexed 293 recordings before December 18 UTC, including 48
unlabeled clips at extraction. The [indexing guide](pipeline.md#visual-search-in-label-studio)
covers updates. The index excludes newer footage for detector evaluation.
The behavior holdout cutoff is still unset on the Pi.

## Tracking follow-up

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

## Continuous tracking pilot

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

## Rear-tray retraining (2026-12-18)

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

## Earlier December 18 detector review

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

## Capture rollout and Pi baseline

- Deployed motion-triggered segment capture and [15-minute sampling](../agent/README.md#collect-quiet-periods). At 14:45 PST the Pi saved the first scheduled clip with zero motion. It decoded to 180 frames in 12 seconds at 640 × 360.
- With capture running at 0.15 detector confidence, both models took 148 ms median. P95 was 156 ms for hires and 154 ms for the tray model. All 75 timed frames per model finished within 200 ms.
- All 52 agent tests and 20 server tests passed. The separate decoder parity check passed at 8 and 16 samples on five Pi clips, including the first scheduled recording.

## Rerun older comparisons

- In `notes/detector/`, run `../../server/.venv/bin/python compare_day.py 2026-12-19 --score` to rescore the fixed sample. The output lists matches, predictions and reference boxes. Run `PYTHONPATH=../../server ../../server/.venv/bin/python clean/check19.py` for the breakdown using the live inference code. Frame numbers start at zero in `clean/2026-12-19.list`.
- In `notes/detector/`, run `../../server/.venv/bin/python report3.py 0.15` to compare all three models. `round3/` holds the new labels, clip list and Pi benchmark logs. The desktop run is `~/.cache/burrowd/detector/runs/tray512/`.
- On the laptop, `notes/detector/` holds the original `local/` split and revised `clean/` split. Run `../../server/.venv/bin/python clean_score.py dec18 hires.onnx revised.onnx` there to rescore.
