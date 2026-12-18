## Labeling and data

- Unlabeled clip backlog cleared
- More rearing and grooming clips
- Blind 25% re-code and reliability report *
- Prospective temporal holdout cut *
- Event coding for yawns, binkies and scratching

## First promoted model

- int8 backbone within 0.03 macro-F1 of fp32 (gate G4) *
- Seven-class model promoted to the Pi
- Alert threshold calibrated on out-of-fold predictions *
- Pi latency benchmark for the promoted model
- Live behavior predictions on the public demo
- Email alerts for non-resting behaviors

## Capture and reliability

- Motion clips that wait for the segment containing the motion *
- Server rejection of empty clip uploads
- Motion-only notice on the public demo
- Bunny Tracker name in agent logs and service names

## Water and room tracking

- 24-hour load cell trial with raw data check *
- Water sensor service with BME280 temperature and humidity *
- Water API with monthly JSONL storage
- Low water, low intake and heat alerts
- Water and room panel on the dashboard

## Paper

- Written claim and target venue *
- Baseline comparisons, learning curve and figures *
- Augmentation and crop comparisons
- Pose comparison with annotated keypoints *
- Frozen artifact snapshot
- Preprint draft *
- Privacy-reviewed dataset and reproduction release
