#!/usr/bin/env bash
# Start/stop recording (bound to a key and the waybar left click) via
# sttich-dictate.sh next to this script.
#
# The text goes into the window in which the recording was started, then
# Enter is pressed. The text is awaited in that window; if another window is in
# front by then, the text only stays in the clipboard (see sttich-dictate.sh).
# --no-enter (e.g. $mod+Alt+Shift+r, waybar middle click) only inserts; the
# option only matters when stopping.
# --cancel (e.g. $mod+Alt+Ctrl+r): discard the running recording, insert
# nothing (the recording is kept for sttich-dictate.sh retry).
# --right (waybar right click): discard the running recording or, if none is
# running, send the last one again.
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
SD="$HERE/sttich-dictate.sh"
STATE="${XDG_RUNTIME_DIR:-/tmp}/sttich-dictate.recording"

if [ "${1:-}" = "--right" ]; then
    [ -f "$STATE" ] || exec "$SD" retry
    set -- --cancel
fi

if [ "${1:-}" = "--cancel" ]; then
    [ -f "$STATE" ] || exit 0
    rm -f "$STATE"
    exec "$SD" cancel
fi

if [ -f "$STATE" ]; then
    # Remove STATE first: pressing again during transcription then starts a new
    # recording instead of stopping a second time.
    rm "$STATE"
    stop_args=()
    body="Recording stopped"
    if [ "${1:-}" = "--no-enter" ]; then
        stop_args=(--no-enter)
    else
        body+=" ⏎"
    fi
    notify-send -t 2000 -i microphone-sensitivity-muted "Dictation" "$body"
    # Returns only once the transcript is inserted (or none came).
    "$SD" stop "${stop_args[@]}"
else
    touch "$STATE"
    "$SD" start
    notify-send -t 10000 -i microphone-sensitivity-high "Dictation" "🎙️ Recording..."
fi
