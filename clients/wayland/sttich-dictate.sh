#!/usr/bin/env bash
# Dictation via the streaming endpoint of a sttich-server.
#
#   sttich-dictate.sh start          start recording (sttich-toggle.sh)
#   sttich-dictate.sh stop [--no-enter]
#                                    stop recording, wait until the text is
#                                    inserted (sttich-toggle.sh); without
#                                    --no-enter, Enter is pressed afterwards
#   sttich-dictate.sh cancel         discard the recording: insert nothing, the
#                                    file is kept for retry
#   sttich-dictate.sh retry [n]      send the n-th saved recording (1 = newest)
#                                    again, text goes to the clipboard
#
# How it works: pw-record writes raw 16 kHz mono s16le into a file under
# ~/.local/state/sttich-dictate/recordings/ — exactly the format of the
# streaming endpoint. tail follows the file from the start and passes it on to
# POST /v1/audio/stream via chunked curl; the server already transcribes while
# you are still speaking. The file is also a buffer (while the local service
# is still starting) and a backup: if the stream fails, the same file goes to
# the next address; if nobody answers, it stays for retry. The last five
# recordings are kept.
#
# Addresses: STTICH_DICTATE_URLS (space-separated), remote first, local last,
# e.g. "http://gpu-server:9001 http://127.0.0.1:9001": a sttich-server with a GPU
# in the LAN/VPN; if it does not answer within REMOTE_TIMEOUT, the local one
# (CPU; Parakeet or Moonshine) is the fallback. Default: local only.
# REMOTE_TIMEOUT: STTICH_DICTATE_REMOTE_TIMEOUT or
# ~/.config/sttich-dictate/remote-timeout, seconds, default 3. A cold VPN
# tunnel (after a network change or idle time) needs more than 1 s to come up;
# waiting costs no audio, the recording is already running.
# A local address (127.0.0.1/localhost) starts the systemd user service
# STTICH_DICTATE_SERVICE on demand; after each dictation an idle timer stops
# it again after STTICH_DICTATE_IDLE.
#
# Language: STTICH_DICTATE_LANGUAGE, default de.
#
# Gain: STTICH_DICTATE_GAIN or ~/.config/sttich-dictate/gain, linear factor
# for pw-record --volume, default 1. The server's VAD loses microphones that
# are too quiet, entirely or block by block. Raising the gain at the source is
# better, then every app benefits.
#
# Each recording runs as its own systemd-run unit sttich-dictate-<time>, so
# the output is in the journal: journalctl --user -t sttich-dictate
#
# The text is inserted into the window that had focus at the start. If focus
# moved meanwhile (for example a tap on the waybar icon to stop the recording,
# which focuses another output), that window gets focus back first and the text
# lands there. If it is gone, the text stays in the clipboard only instead of
# landing, Enter included, in the wrong window.
#
# Music: STTICH_DICTATE_MEDIA, default pause. pause fades the output out,
# pauses every MPRIS player that is playing (Spotify, YouTube in the browser,
# mpv …), and after the recording starts exactly those again and fades back
# in. duck fades the output down to STTICH_DICTATE_DUCK (fraction, default 0.2)
# instead and back up afterwards, for sources without MPRIS. off leaves sound
# alone. The fade runs alongside pw-record, the first words are not delayed.
#
# Paste: STTICH_DICTATE_PASTE, default sttich-paste.sh next to this script
# (Ctrl+Shift+V in terminals, Ctrl+V elsewhere). Empty = clipboard only.
#
# The remaining STTICH_DICTATE_* variables exist for testing (own source, fake
# server, clipboard and paste redirected), not for everyday use.

set -uo pipefail
umask 077

SELF=$(readlink -f "${BASH_SOURCE[0]}")
HERE=$(dirname "$SELF")
URLS=${STTICH_DICTATE_URLS:-"http://127.0.0.1:9001"}
SERVICE=${STTICH_DICTATE_SERVICE-sttich-server}
IDLE=${STTICH_DICTATE_IDLE:-10min}
START_TIMEOUT=${STTICH_DICTATE_START_TIMEOUT:-180}
STATE=${STTICH_DICTATE_STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/sttich-dictate}
RUN=${STTICH_DICTATE_RUN:-${XDG_RUNTIME_DIR:-/tmp}/sttich-dictate}
TARGET=${STTICH_DICTATE_TARGET:-}
LANGUAGE=${STTICH_DICTATE_LANGUAGE:-de}
# wl-copy stays around as a background process and serves the text until
# something else is copied. Inside the unit, systemd would kill it when the
# unit ends and the clipboard would be empty right after dictating. Hence its
# own scope.
COPY=${STTICH_DICTATE_COPY:-systemd-run --user --scope --quiet --collect wl-copy}
PASTE=${STTICH_DICTATE_PASTE-$HERE/sttich-paste.sh}
# Pause between text and Enter. If Enter arrives in the same burst, TUIs such
# as Claude Code still treat it as part of the paste.
ENTER_DELAY=0.15
GAIN_FILE=${XDG_CONFIG_HOME:-$HOME/.config}/sttich-dictate/gain
GAIN=${STTICH_DICTATE_GAIN:-$(tr -d '[:space:]' 2>/dev/null <"$GAIN_FILE")}
[[ ${GAIN:-} =~ ^[0-9]+([.][0-9]+)?$ ]] || GAIN=1
REMOTE_TIMEOUT_FILE=${XDG_CONFIG_HOME:-$HOME/.config}/sttich-dictate/remote-timeout
REMOTE_TIMEOUT=${STTICH_DICTATE_REMOTE_TIMEOUT:-$(tr -d '[:space:]' 2>/dev/null <"$REMOTE_TIMEOUT_FILE")}
[[ ${REMOTE_TIMEOUT:-} =~ ^[0-9]+([.][0-9]+)?$ ]] || REMOTE_TIMEOUT=3
MEDIA=${STTICH_DICTATE_MEDIA:-pause}
DUCK=${STTICH_DICTATE_DUCK:-0.2}
[[ $DUCK =~ ^[0-9]+([.][0-9]+)?$ ]] || DUCK=0.2
SINK=@DEFAULT_AUDIO_SINK@
KEEP=5
TAG=sttich-dictate
QUERY="language=$LANGUAGE&response_format=json"

RECORDINGS="$STATE/recordings"
STATUS="$RUN/status.json"

log() {
    echo "$*" >&2
    # Outside the unit (stop, retry from waybar/sway) stderr would be lost.
    [ -n "${INVOCATION_ID:-}" ] || logger -t "$TAG" -- "$*"
}

notify() {
    [ "${STTICH_DICTATE_NOTIFY:-1}" = 1 ] || return 0
    notify-send "$@" 2>/dev/null || true
}

# Waybar status (read by sttich-waybar.sh).
# *-local: dictation runs on the local fallback instead of the remote server,
# with its own icon so this does not go unnoticed.
status() {
    local class=$1 tooltip=$2 text
    case $class in
        inactive) text="󰍭" ;;
        active|processing) text="󰍬" ;;
        active-local|processing-local) text="󰍬󰌢" ;;
        *) text="󰍭" ;;
    esac
    mkdir -p "$RUN"
    jq -cn --arg t "$text" --arg c "$class" --arg tt "$tooltip" \
        '{text: $t, alt: $c, class: $c, tooltip: $tt}' >"$STATUS.tmp" &&
        mv "$STATUS.tmp" "$STATUS"
    # The waybar module does not poll; it re-reads the status only on this
    # signal. No -f: that would also match unrelated processes.
    pkill -RTMIN+12 waybar 2>/dev/null || true
}

is_local() {
    case $1 in
        http://127.0.0.1:*|http://localhost:*|http://\[::1\]:*) return 0 ;;
    esac
    return 1
}

# Local 1 s, remote REMOTE_TIMEOUT; $2 sets the deadline explicitly.
healthy() {
    local t=${2:-}
    [ -n "$t" ] || { is_local "$1" && t=1 || t=$REMOTE_TIMEOUT; }
    curl -sf -m "$t" "$1/health" >/dev/null
}

# Starts the local service (without waiting) and stops the idle timer so it
# does not fire in the middle of a dictation.
kick_service() {
    [ -n "$SERVICE" ] || return 0
    systemctl --user stop "$TAG-idle.timer" 2>/dev/null
    # After a crash the unit is in state failed; wait_healthy would otherwise
    # read that as a failure right away, before the start takes effect.
    systemctl --user reset-failed "$SERVICE" 2>/dev/null
    systemctl --user start --no-block "$SERVICE"
}

wait_healthy() {
    local url=$1 deadline=$((SECONDS + START_TIMEOUT))
    while [ $SECONDS -lt $deadline ]; do
        healthy "$url" && return 0
        if [ -n "$SERVICE" ] && systemctl --user is-failed --quiet "$SERVICE"; then
            log "$SERVICE failed (journalctl --user -u $SERVICE)"
            return 1
        fi
        sleep 0.2
    done
    log "$url not answering after ${START_TIMEOUT}s"
    return 1
}

# First address that answers. If none does, the local service is kicked and
# waited for — the audio goes into the file meanwhile.
pick_url() {
    local u
    for u in $URLS; do
        if healthy "$u"; then echo "$u"; return 0; fi
        is_local "$u" || log "$u not answering within ${REMOTE_TIMEOUT}s"
    done
    status active-local "Recording · local (remote server unreachable)"
    for u in $URLS; do
        is_local "$u" && [ -n "$SERVICE" ] || continue
        kick_service
        if wait_healthy "$u"; then echo "$u"; return 0; fi
    done
    return 1
}

# Evaluate the response; prints the text, status 1 on error.
read_text() {
    local code=$1 resp=$2
    if [ "$code" != 200 ]; then
        log "HTTP $code: $(head -c 300 "$resp" 2>/dev/null)"
        return 1
    fi
    jq -er '.text' "$resp" || { log "response without text: $(head -c 300 "$resp")"; return 1; }
}

post_file() {
    local url=$1 file=$2 resp=$3 code
    code=$(curl -sS --connect-timeout 2 -X POST --data-binary @"$file" \
        -H 'Content-Type: application/octet-stream' \
        -o "$resp" -w '%{http_code}' "$url/v1/audio/stream?$QUERY") || code=000
    read_text "$code" "$resp"
}

# Send the file to the addresses AFTER $1 (empty = all), starting the local
# one if needed. If $1 itself was local, it gets another turn at the end: if
# the local service crashed mid-dictation, kick_service restarts it.
fallback() {
    local skip=$1 file=$2 resp=$3 u seen='' list=$URLS
    [ -z "$skip" ] && seen=1
    is_local "$skip" && list="$list $skip"
    for u in $list; do
        if [ -z "$seen" ]; then [ "$u" = "$skip" ] && seen=1; continue; fi
        if ! healthy "$u"; then
            is_local "$u" && [ -n "$SERVICE" ] || continue
            kick_service
            wait_healthy "$u" || continue
        fi
        log "sending $(basename "$file") to $u"
        if post_file "$u" "$file" "$resp" >/dev/null; then echo "$u"; return 0; fi
    done
    return 1
}

rotate() {
    find "$RECORDINGS" -maxdepth 1 -name '*.pcm' -printf '%f\n' | sort -r |
        tail -n +$((KEEP + 1)) | while read -r f; do rm -f -- "$RECORDINGS/$f"; done
}

arm_idle() {
    local used=$1
    [ -n "$SERVICE" ] && is_local "$used" || return 0
    systemctl --user stop "$TAG-idle.timer" 2>/dev/null
    systemctl --user reset-failed "$TAG-idle.timer" "$TAG-idle.service" 2>/dev/null
    systemd-run --user --quiet --unit="$TAG-idle" --on-active="$IDLE" \
        systemctl --user stop "$SERVICE"
}

# con_id of the focused sway window, empty without sway.
focused_con() {
    swaymsg -t get_tree 2>/dev/null |
        jq -r 'first(.. | objects | select(.focused == true) | .id) // empty' 2>/dev/null
}

deliver() {
    local text=$1 id=$2 want now
    if [ -z "${text//[[:space:]]/}" ]; then
        log "no text recognised"
        notify -t 3000 -i microphone-sensitivity-muted "Dictation" "No text recognised"
        return 0
    fi
    printf '%s' "$text" | $COPY
    [ -n "$PASTE" ] || return 0

    want=$(cat "$RUN/$id.con" 2>/dev/null)
    now=$(focused_con)
    if [ -n "$want" ] && [ "$now" != "$want" ]; then
        # Focus the start window again (still open?) and only paste if that worked.
        swaymsg "[con_id=$want] focus" >/dev/null 2>&1
        sleep 0.1
        now=$(focused_con)
        if [ "$now" != "$want" ]; then
            log "window changed and gone, not inserted"
            notify -t 5000 -i edit-paste "Dictation · window changed" \
                "Not inserted, the text is in the clipboard."
            return 0
        fi
        log "window changed, refocused the start window"
    fi
    "$PASTE"
    [ -e "$RUN/$id.noenter" ] && return 0
    sleep "$ENTER_DELAY"
    wtype -k Return
    return 0
}

# --- Music: pause or duck while recording -------------------------------------
# State per recording in $RUN/<id>.media: first line the output volume before,
# then the players that were paused.

sink_volume() {
    # "Volume: 0.40" or "Volume: 0.40 [MUTED]"; muted counts as nothing to fade.
    wpctl get-volume "$SINK" 2>/dev/null | awk '!/MUTED/ && $1 == "Volume:" { print $2 }'
}

# fade FROM TO SECONDS: output volume in steps of 50 ms.
fade() {
    local v
    for v in $(awk -v a="$1" -v b="$2" -v t="$3" 'BEGIN {
            n = int(t / 0.05); if (n < 1) n = 1
            for (i = 1; i <= n; i++) printf "%.3f\n", a + (b - a) * i / n }'); do
        wpctl set-volume "$SINK" "$v" 2>/dev/null
        sleep 0.05
    done
}

media_hold() {
    local id=$1 vol p players=()
    [ "$MEDIA" = off ] && return 0
    vol=$(sink_volume)
    if [ "$MEDIA" = duck ]; then
        [ -n "$vol" ] || return 0
        echo "$vol" >"$RUN/$id.media"
        fade "$vol" "$(awk -v v="$vol" -v d="$DUCK" 'BEGIN { printf "%.3f", v * d }')" 0.4
        return 0
    fi
    for p in $(playerctl -l 2>/dev/null); do
        [ "$(playerctl -p "$p" status 2>/dev/null)" = Playing ] && players+=("$p")
    done
    [ ${#players[@]} -gt 0 ] || return 0
    printf '%s\n' "$vol" "${players[@]}" >"$RUN/$id.media"
    [ -n "$vol" ] && fade "$vol" 0 0.4
    for p in "${players[@]}"; do playerctl -p "$p" pause 2>/dev/null; done
    if [ -n "$vol" ]; then
        # Let the players stop before the volume comes back, else a blip.
        sleep 0.3
        wpctl set-volume "$SINK" "$vol" 2>/dev/null
    fi
    log "paused: ${players[*]}"
}

media_release() {
    local id=$1 vol p players=()
    [ -e "$RUN/$id.media" ] || return 0
    { read -r vol; mapfile -t players; } <"$RUN/$id.media"
    rm -f "$RUN/$id.media"
    if [ "$MEDIA" = duck ]; then
        fade "$(sink_volume)" "$vol" 1
        return 0
    fi
    [ -n "$vol" ] && wpctl set-volume "$SINK" 0 2>/dev/null
    for p in "${players[@]}"; do playerctl -p "$p" play 2>/dev/null; done
    [ -n "$vol" ] && fade 0 "$vol" 1
    log "resumed: ${players[*]}"
}

# --- The recording itself, runs inside the unit ------------------------------
session() {
    local id=$1 file="$RECORDINGS/$1.pcm" resp="$RUN/$1.json" url='' used='' text='' code=000
    status active "Recording"
    pw-record ${TARGET:+--target "$TARGET"} --volume "$GAIN" --raw --rate 16000 \
        --channels 1 --format s16 "$file" &
    local rec=$!
    echo "$rec" >"$RUN/$id.pid"
    log "recording $id (pw-record $rec, gain $GAIN)"
    # Alongside the recording; the release waits for it.
    media_hold "$id" &
    local hold=$!

    if ! url=$(pick_url); then
        log "no address reachable"
    elif [ -e "$RUN/$id.cancel" ]; then
        # Discarded while the local service was still starting.
        :
    else
        log "streaming to $url"
        if is_local "$url"; then
            touch "$RUN/$id.local"
            status active-local "Recording · local (remote server unreachable)"
        fi
        for _ in $(seq 50); do [ -e "$file" ] && break; sleep 0.05; done
        code=$(tail -c +1 -s 0.1 -f --pid="$rec" "$file" |
            curl -sS --connect-timeout 2 -X POST -T - \
                -H 'Content-Type: application/octet-stream' \
                -o "$resp" -w '%{http_code}' "$url/v1/audio/stream?$QUERY") || code=000
        # Stream gone, recording still running: restart the local service right
        # away so the fallback on stop does not have to wait for it.
        if [ "$code" != 200 ] && kill -0 "$rec" 2>/dev/null && is_local "$url"; then
            log "stream aborted (HTTP $code), recording continues"
            kick_service
        fi
    fi

    wait "$rec" 2>/dev/null
    rm -f "$RUN/$id.pid"
    # Music back right away, not only after the text: in the background, the
    # fade-in must not delay the transcription. On exit the session waits for
    # it, otherwise systemd would kill it with the unit.
    wait "$hold" 2>/dev/null
    media_release "$id" &
    trap wait EXIT
    local bytes
    bytes=$(stat -c %s "$file" 2>/dev/null || echo 0)
    log "recording finished: $((bytes / 32000)) s"

    if [ -e "$RUN/$id.cancel" ]; then
        log "discarded, saved: $file"
        rm -f "$RUN/$id.cancel" "$RUN/$id.con" "$RUN/$id.noenter" "$RUN/$id.local" "$resp"
        status inactive "Ready"
        rotate
        arm_idle "$url"
        return 0
    fi

    if [ -n "$url" ] && text=$(read_text "$code" "$resp"); then
        used=$url
    else
        [ -n "$url" ] && log "stream to $url failed, fallback with the file"
        status processing "Fallback …"
        used=$(fallback "$url" "$file" "$resp") && text=$(jq -r '.text' "$resp")
        is_local "$used" && touch "$RUN/$id.local"
    fi
    rm -f "$resp"

    if [ -n "$used" ]; then
        log "text from $used, $(printf '%s' "$text" | wc -w) words"
        deliver "$text" "$id"
        status inactive "Ready"
    else
        log "not transmitted, saved: $file"
        status error "Not transmitted – sttich-dictate.sh retry"
        notify -u critical -i dialog-error "Dictation not transmitted" \
            "Recording saved ($id). Send again: sttich-dictate.sh retry"
    fi
    rm -f "$RUN/$id.con" "$RUN/$id.noenter" "$RUN/$id.local"
    rotate
    arm_idle "${used:-$url}"
    [ -n "$used" ]
}

# --- Commands ------------------------------------------------------------------
current() {
    local id pid
    id=$(cat "$RUN/current" 2>/dev/null) || return 1
    pid=$(cat "$RUN/$id.pid" 2>/dev/null) || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    echo "$id $pid"
}

cmd_start() {
    if current >/dev/null; then
        log "recording already running"
        return 1
    fi
    mkdir -p "$RECORDINGS" "$RUN"
    local id env=() v
    id=$(date +%Y%m%d-%H%M%S)
    # Pasting and notifications need the sway session.
    for v in PATH WAYLAND_DISPLAY SWAYSOCK DBUS_SESSION_BUS_ADDRESS XDG_CONFIG_HOME \
             XDG_STATE_HOME $(compgen -e | grep '^STTICH_DICTATE_'); do
        [ -n "${!v+x}" ] && env+=(-E "$v")
    done
    echo "$id" >"$RUN/current"
    # The target is the window at the start, see deliver.
    focused_con >"$RUN/$id.con"
    # Before pw-record: otherwise the first words fall into the unit start.
    status active "Recording"
    systemd-run --user --quiet --collect --unit="$TAG-$id" \
        -p SyslogIdentifier="$TAG" "${env[@]}" "$SELF" _session "$id"
}

cmd_stop() {
    local id pid
    # Right after start, pw-record may not be running yet: wait briefly.
    for _ in $(seq 20); do current >/dev/null && break; sleep 0.1; done
    if ! read -r id pid < <(current); then
        log "no recording running"
        return 1
    fi
    # The marker before the signal: the unit only reads it when pasting.
    [ "${1:-}" = --no-enter ] && touch "$RUN/$id.noenter"
    kill -INT "$pid"
    if [ -e "$RUN/$id.local" ]; then
        status processing-local "Transcribing · local"
    else
        status processing "Transcribing …"
    fi
    # Only return once the text is inserted.
    while systemctl --user is-active --quiet "$TAG-$id"; do sleep 0.1; done
}

cmd_cancel() {
    local id pid
    for _ in $(seq 20); do current >/dev/null && break; sleep 0.1; done
    if ! read -r id pid < <(current); then
        log "no recording running"
        return 1
    fi
    # The marker first: the unit checks it as soon as pw-record ends.
    touch "$RUN/$id.cancel"
    kill -INT "$pid"
    status inactive "Ready"
    notify -t 3000 -i microphone-sensitivity-muted "Dictation discarded" \
        "Recording saved ($id). Changed your mind: sttich-dictate.sh retry"
}

cmd_retry() {
    local n=${1:-1} file text used resp
    file=$(find "$RECORDINGS" -maxdepth 1 -name '*.pcm' 2>/dev/null | sort -r | sed -n "${n}p")
    if [ -z "$file" ]; then
        log "no recording no. $n"
        return 1
    fi
    mkdir -p "$RUN"
    resp=$(mktemp -p "$RUN")
    status processing "Sending again …"
    if used=$(fallback "" "$file" "$resp"); then
        text=$(jq -r '.text' "$resp")
        rm -f "$resp"
        printf '%s' "$text" | $COPY
        log "retry $(basename "$file") via $used"
        status inactive "Ready"
        notify -t 4000 -i edit-paste "Dictation" "Text in the clipboard ($(basename "$file" .pcm))"
        arm_idle "$used"
        [ -t 1 ] && printf '%s\n' "$text"
        return 0
    fi
    rm -f "$resp"
    status error "Not transmitted – sttich-dictate.sh retry"
    notify -u critical -i dialog-error "Dictation" "Failed again: $(basename "$file")"
    return 1
}

case ${1:-} in
    start) cmd_start ;;
    stop) shift; cmd_stop "$@" ;;
    cancel) cmd_cancel ;;
    retry) shift; cmd_retry "$@" ;;
    _session) session "$2" ;;
    *) sed -n '2,13p' "$SELF" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
