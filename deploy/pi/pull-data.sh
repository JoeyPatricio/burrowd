#!/usr/bin/env bash
# Copy the Pi's data/ (recordings, labels and their sidecars, autolabels,
# hidden, monitor state, activity log, label backups) into this checkout's
# data/, so this machine holds the archive and training reads current labels.
# Run it before a training run.
#
#   deploy/pi/pull-data.sh user@host YYYY-MM-DD
#
# The date is HOLDOUT_CUTOFF from the Pi's data/.env, which only its service
# user can read. Clips from that UTC day on and their labels stay on the Pi.
# Set BURROWD_PI_ROOT if the Pi's checkout is not /opt/burrowd.
#
# One way, Pi to here. The Pi is where labelling happens, so its labels.json
# replaces the local one. Nothing is deleted here: a clip removed or pruned on
# the Pi stays. data/.env and sessions.json stay behind, they are the
# Pi's secrets. Rolling segments, tmp/ and the heatmap cache are not
# worth copying.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PI="${1:-}"
CUTOFF="${2:-}"
if [ -z "$PI" ] || ! [[ "$CUTOFF" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
  echo "Usage: $0 user@host YYYY-MM-DD   (the Pi's HOLDOUT_CUTOFF)" >&2
  exit 2
fi
REMOTE_DATA="${BURROWD_PI_ROOT:-/opt/burrowd}/data/"

if ! command -v rsync >/dev/null; then
  echo "rsync is not installed on this machine." >&2
  exit 1
fi

# Imports are never holdout (server/app/lib/holdout.py). Any other clip without
# a capture time in its name stays on the Pi. Listing the clips to copy, not the
# ones to skip, also leaves out clips recorded while this runs.
CLIPS="$(mktemp)"
trap 'rm -f "$CLIPS"' EXIT
rsync --list-only "$PI:${REMOTE_DATA}recordings/" | awk -v cutoff="$CUTOFF" '
  $NF !~ /^recording-.*\.webm$/ { next }
  $NF ~ /^recording-import-/ { print "/recordings/" $NF; next }
  match($NF, /[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T/) &&
    substr($NF, RSTART, 10) < cutoff { print "/recordings/" $NF }
' > "$CLIPS"

# -rlt, not -a: keep modification times (some capture-time fallbacks read a
# recording's mtime), but not the burrowd owner or the Pi's modes.
rsync -rlt --human-readable --info=stats1,progress2 \
  --exclude '/.env' --exclude '/sessions.json*' \
  --exclude '/tmp/' --exclude '/agent/segments/' \
  --exclude '/heatmaps/' --exclude '/labels.holdout.json*' \
  --exclude '/backups/labels.holdout-*' \
  --include-from "$CLIPS" --exclude '/recordings/*' \
  "$PI:$REMOTE_DATA" "$ROOT/data/"

echo "Pulled $PI:$REMOTE_DATA into $ROOT/data/"
echo "Recordings here: $(find "$ROOT/data/recordings" -type f | wc -l)"
