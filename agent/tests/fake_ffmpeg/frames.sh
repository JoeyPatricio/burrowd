#!/bin/sh
# Writes 20 raw frames as fast as the pipe takes them, then idles. Each frame
# is a stacked 640x360 and 224x224 pair (640*584*3 bytes) and its first byte is
# its number, 1-20.
frame() { printf "\\$(printf '%03o' "$1")"; head -c 1121279 /dev/zero; }
i=1
while [ "$i" -le 20 ]; do frame "$i"; i=$((i + 1)); done
exec sleep 30
