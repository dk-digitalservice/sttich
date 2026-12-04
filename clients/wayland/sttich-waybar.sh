#!/usr/bin/env bash
# Waybar status of the dictation. sttich-dictate.sh writes it on every state
# change; before the first dictation since login the status is "ready".
cat "${XDG_RUNTIME_DIR:-/tmp}/sttich-dictate/status.json" 2>/dev/null ||
    echo '{"text":"󰍭","alt":"inactive","class":"inactive","tooltip":"Ready"}'
