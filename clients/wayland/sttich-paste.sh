#!/usr/bin/env bash
# Paste the clipboard into the focused window: Ctrl+Shift+V in terminals,
# Ctrl+V everywhere else (sway + wtype).
#
# STTICH_DICTATE_TERMINALS: space-separated app_ids / X11 classes, lower case,
# glob patterns allowed. Default: common terminal emulators.
read -r -a TERMINALS <<<"${STTICH_DICTATE_TERMINALS:-foot footclient kitty alacritty org.wezfurlong.wezterm com.mitchellh.ghostty org.gnome.console org.gnome.terminal xterm konsole}"

APP_ID=$(swaymsg -t get_tree | jq -r '.. | objects | select(.focused == true) | .app_id // .window_properties.class // ""' 2>/dev/null | grep -v '^$' | head -1)
APP_ID=${APP_ID,,}

for term in "${TERMINALS[@]}"; do
    # shellcheck disable=SC2053  # glob match is intended
    if [[ "$APP_ID" == $term ]]; then
        wtype -M ctrl -M shift -k v -m shift -m ctrl
        exit
    fi
done

wtype -M ctrl -k v -m ctrl
