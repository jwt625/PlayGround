#!/bin/sh
# Runs a command when one of three places is free, so that at most three test browsers run at once.
# usage: sh scripts/slot.sh node scripts/shot.mjs ...
d="${TMPDIR:-/tmp}/ria_slots"; mkdir -p "$d"
while :; do
  for i in 1 2 3; do
    if mkdir "$d/$i" 2>/dev/null; then
      echo $$ > "$d/$i/pid"; trap 'rm -f "$d/$i/pid"; rmdir "$d/$i" 2>/dev/null' EXIT; trap 'exit 1' INT TERM
      nice -n 15 "$@"; exit $?
    fi
    p=$(cat "$d/$i/pid" 2>/dev/null); if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null; then rm -f "$d/$i/pid"; rmdir "$d/$i" 2>/dev/null; fi
  done
  sleep 1
done
