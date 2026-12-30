#!/bin/zsh
# One command: make sure the camera program runs, wait for the camera, focus.
# focus.sh            focus (moves the stage)
# focus.sh --check    only report the camera connection; moves nothing, no live view
# focus.sh --stop     switch live view off and end the camera program
cd "${0:A:h}/.." || exit 1
url=http://127.0.0.1:47655
session=eos
phase() { curl -sm 2 $url/status | sed -n 's/.*"phase": "\(.*\)".*/\1/p' }

if [[ "$1" == --stop ]]; then
  pid=$(pgrep -f "python3? -u scripts/camera_link.py.*--http 47655" | tail -1)
  [[ -n "$pid" ]] && kill -TERM $pid && sleep 4
  tmux kill-session -t $session 2>/dev/null
  echo "camera program stopped"; exit 0
fi

if [[ -z "$(phase)" ]]; then
  tmux kill-session -t $session 2>/dev/null
  tmux new-session -d -s $session "caffeinate -i uv run --no-project python -u scripts/camera_link.py --present --http 47655"
fi
for i in {1..30}; do
  p=$(phase)
  [[ "$p" == "connected, live view off" || "$p" == holding* ]] && break
  sleep 1
done
echo "camera: ${p:-program did not start}"
if [[ "$p" != "connected, live view off" ]]; then
  echo "Camera not on Wi-Fi yet. It usually rejoins by itself after being switched on. If not: Wi-Fi function > Remote control (EOS Utility) > Connect > OK. The program keeps waiting."
  exit 1
fi
[[ "$1" == --check ]] && exit 0
exec uv run --no-project --with bleak --with numpy --with pillow python scripts/autofocus.py
