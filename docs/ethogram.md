# burrowd ethogram (v2)

The coding manual for labeling clips. The seven states plus `out_of_view` are
declared in `server/shared/labels.py` and `client/src/labels.js`. If a
definition changes, bump `ETHOGRAM_VERSION` in both, update the text in
`labels.js`, and recode everything.

Definitions and quotes come from the NC3Rs / IAT / RSPCA laboratory rabbit
ethogram (citations in [references](references.md)). **[deviation]** marks a
category this project collapses or drops.

Rules:

1. Only states are coded, and exactly one applies at any instant. Yawns fold
   into `resting_sitting` and binkies into `locomotion_rapid`.
2. Categories that depend on eye aperture or ear position are merged, because
   they aren't visible at the model's 224x224 input.

## States

Listed in the order they appear in `LABELS`.

### `resting_lying`
Trunk on the ground. Includes limbs tucked under, limbs outstretched, and
contact-lying with a conspecific.

> NC3Rs *Resting*: "Lying, limbs tucked under: resting with trunk on ground,
> hindlimbs tucked under the forelimbs lying under or forward stretched from
> body. Lying, limbs outstretched: resting with body trunk on ground, all four
> limbs outstretched and belly exposed."

**[deviation]** NC3Rs `Sleep` and `Dozing` are merged into the two resting
states because they depend on eye aperture. This study can't report sleep.

- **Onset:** trunk contacts ground and forward motion ceases.
- **Offset:** trunk lifts off the ground, or locomotion begins.
- **Not:** a body-roll in progress (transient, code the surrounding state).

### `resting_sitting`
Upright and stationary, rear end and forepaws on the ground, trunk off the
ground.

> NC3Rs *Resting*: "Sitting: in upright stationary position, with rear end and
> forepaws on ground and ears down. Sitting alert: as above, but with ears erect."

**[deviation]** `Sitting` and `Sitting alert` are merged because ear position
isn't reliable at this resolution.

- **Onset:** forepaws contact ground with trunk raised, motion ceases.
- **Offset:** forepaws leave the ground (becomes `rearing`), trunk lowers
  (becomes `resting_lying`), or locomotion begins.
- **Includes yawning.** Yawns are not coded separately (see the intro),
  and a rabbit that yawns is almost always sitting or lying. Code
  the posture and ignore the yawn.

### `rearing`
Sitting up on the hindlimbs with **both** forepaws off the ground.

> NC3Rs *Rearing*: "Sitting up on hind-limbs with both forepaws off the ground;
> ears partly or fully down." *Rearing alert*: "As above but with ears erect."

**[deviation]** `Rearing` and `Rearing alert` are merged for the same reason.

- **Onset:** the second forepaw leaves the ground.
- **Offset:** either forepaw returns to the ground.
- **Includes** forepaws raised against an object while the rabbit leans on it.
- **Label only.** Keep coding it, but the model doesn't train on it or predict
  it. Only 13 clips had been coded by December 22, 2026.

### `locomotion`
Ordinary forward movement: hopping or walking.

> NC3Rs *Locomotory*: "Hopping: forward movement achieved by alternate extension
> of fore and hindlimbs. Distinguished from running by its slower speed and
> shorter distance covered per forward jump."

- **Onset:** first forward displacement of the body.
- **Offset:** 1 s with no net displacement.
- **Not:** rapid running, which is `locomotion_rapid`.

### `locomotion_rapid`
Running: sustained rapid forward movement, typically a circuit of the room.

> NC3Rs *Locomotory*: "Running: rapid forward movement achieved by alternate,
> fully-stretched extension of fore and hindlimbs."

- **Onset:** gait changes from hopping to fully-stretched running.
- **Offset:** 1 s at hopping pace or slower.
- **Boundary rule:** bouts separated by under 2 s are one bout.
- **Includes binkies.** Frisky hops are not counted separately (see the
  intro). A bout containing them is still `locomotion_rapid`. A
  binky performed from standing, with no running bout around it, is coded by
  the posture it returns to.

### `grooming`
Self-directed licking, nibbling, or forelimb passes over the body.

> NC3Rs *Grooming*: "Self-groom: A full body groom is usually preceded by
> air-boxing. The forelimbs are the licked and passed over the head and ears,
> prior to licking/nibbling of fur over the rest of the body. Allogroom: Rabbits
> may also lick the fur of another rabbit."

- **Onset:** first forelimb pass over the head, or first contact of tongue to
  fur. Air-boxing (NC3Rs: "fast forward flicking of forelimbs whilst rabbit sits
  upright on haunches") reliably precedes a full body groom and is coded as part
  of the grooming bout.
- **Offset:** 3 s with no grooming action. Grooming is naturally intermittent,
  so a short gap is within a bout, not between bouts.
- **Allogrooming:** coded as `grooming` with an `allo` modifier, not a separate
  state. Only meaningful if more than one rabbit is in frame.
- **Not:** `scratching` (hindfoot to own body). That is its own event.

### `feeding`
Ingestion of food or water.

> NC3Rs *Feeding*: "Taking food material into mouth and chewing and swallowing,
> from food dispenser or floor." *Drinking*: "Lapping up water with tongue."
> *Nibbling litter*: "Picking up and nibbling litter, with or without ingestion."

**[deviation]** Feeding, drinking, and nibbling litter are merged unless the
food and water stations are separately identifiable in frame.

**[deviation]** NC3Rs `Coprophagy/re-ingestion` is not coded. It is a normal and
welfare-relevant behaviour but it is not distinguishable from grooming the
hindquarters at this camera angle and resolution.

- **Onset:** head lowers to the food source and chewing begins.
- **Offset:** head lifts away from the food source for more than 2 s.

### `out_of_view`
No rabbit visible, or the focal rabbit is occluded for the majority of the coded
interval. Not a behaviour. Excluded from training but counted and reported, because
the proportion of unusable footage is a real property of the deployment and
belongs in the results.

## Annotation protocol

- **Unit:** clips are 8 s (Clipping Mode) or 12 s (motion clips). Code the
  state that covers most of the clip, only if it covers at least 50%.
  Otherwise leave it unlabeled and flag it uncertain. There is no `mixed`.
- **Focal animal:** with more than one rabbit, code the one nearest the centre
  at clip onset.
- **Uncertainty:** the `uncertain` flag goes in `data/labels.meta.json`. If no
  state fits, leave the clip unlabeled.

## Reliability protocol

Measures one coder's consistency (intra-observer).

1. Freeze this document and finish the first pass over the CV pool.
2. The studio draws a fixed 25% sample (seed 0, rounded up).
3. Re-code it blind in reliability mode. Re-codes go to
   `data/labels.reliability.json`.
4. Run `training.reliability` for per-class Cohen's kappa in
   `server/models/reliability.json`.

## Prospective temporal holdout

Set `HOLDOUT_CUTOFF` in `data/.env` to a date (`YYYY-MM-DD`, midnight UTC) or
an ISO-8601 timestamp and restart the server.

- Clips captured before the cut are the CV pool, labeled into
  `data/labels.json`.
- Clips captured on or after it are holdout. The studio badges them and saves
  their labels to `data/labels.holdout.json`, which nothing that trains, tunes,
  or calibrates reads.
- Capture time comes from the filename timestamp, then the file mtime. A clip
  with neither counts as holdout.
- Imported clips are never holdout. Their labels go to `data/labels.json`, and
  training skips them.
- Holdout clips don't count toward the reliability sample or the clipping cap.
- Zone visit counts and trends include holdout clips, with the clips hidden.
  Don't use those counts to tune or choose a detector.
- Open the holdout file once, for the final evaluation.

Code is in `server/app/lib/holdout.py`.

## Label storage

`data/labels.json` is a flat `{filename: state}` map. Coder, time, ethogram
version, and uncertainty go in `data/labels.meta.json`. `data/labels.v1.json`
archives the v1 labels.

## Where the vocabulary lives

`LABELS` order maps classifier output indices to names. `CODING_ONLY` holds the
codes the model skips. A vocabulary change touches:

- `server/shared/labels.py` and `client/src/labels.js`
- `server/app/lib/valid_labels.py` and `server/app/routers/notify.py`
- `client/src/components/LabelingStudio.jsx` and `RecordingGallery.jsx`
- `agent/src/inference.hpp` (`kLabels`, checked by `agent/tests/test_labels.cpp`)
  and `agent/src/decision.cpp`

Then retrain and rerun `training.calibrate_gate`.
