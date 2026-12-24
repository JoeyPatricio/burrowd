#!/bin/sh
# A JPEG, time for the handler to take it, two larger than the pipe buffer and
# a last one, then one raw frame.
printf '\377\330first\377\331' >&3
sleep 0.2
for i in 1 2; do
    printf '\377\330' >&3
    head -c 200000 /dev/zero >&3
    printf '\377\331' >&3
done
printf '\377\330last\377\331' >&3
printf '\001'
head -c 1121279 /dev/zero
exec sleep 30
