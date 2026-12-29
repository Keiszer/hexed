#!/bin/bash
# hexed-room ARGS: frees room, runs "hexed ARGS", and puts back what it stopped once no hexed server runs.
# Services listed in configs/room-services are stopped. An app is only closed if you answer y.
H=${HEXED_BIN:-$(dirname "$(readlink -f "$0")")/hexed}
LIST=$(dirname "$H")/configs/room-services
MIN_MB=${HEXED_ROOM_MIN_MB:-300}
"$H" status >/dev/null 2>&1 && exec "$H" "$@"   # a server runs already: change nothing
stopped=() apps=()

restore() {
    trap '' INT TERM HUP
    while "$H" status >/dev/null 2>&1; do sleep "${HEXED_ROOM_POLL:-5}"; done
    for s in "${stopped[@]}"; do sudo systemctl start "$s" || echo "hexed-room: start it yourself: sudo systemctl start $s"; done
    for a in "${apps[@]}"; do
        mapfile -d '' -t cmd < "$a"; rm -f "$a"
        setsid -f "${cmd[@]}" >/dev/null 2>&1
    done
}
trap restore EXIT
trap 'exit 130' INT TERM HUP

[ -f "$LIST" ] && mapfile -t services < <(grep -v '^ *#' "$LIST") || services=(vela-npu.service)
# First-generation Snapdragon X: its NPU makes 8 processes at most and cdsprpcd holds one; without it the engine gets an 8th session (twice the context with prompt batches of 4,096)
tr '\0' '\n' < /sys/firmware/devicetree/base/compatible 2>/dev/null | grep -qE '^qcom,x1[ep]' && services+=(cdsprpcd.service)
for s in "${services[@]}"; do
    [ -n "$s" ] && systemctl is-active --quiet "$s" || continue
    echo "hexed-room: stopping $s until hexed closes"
    sudo systemctl stop "$s" && stopped+=("$s")
done

if [ -t 0 ]; then
    keep=" "; p=$$          # this shell, the terminal and everything above it stay
    while [ "$p" -gt 1 ]; do keep+="$(ps -o comm= -p "$p" | tr ' ' '_') "; p=$(ps -o ppid= -p "$p" | tr -d ' '); done
    keep+="systemd gnome-shell plasmashell kwin_wayland Xwayland hexed hexed-engine "
    while read -r mb name <&3; do
        [[ $keep == *" $name "* ]] && continue
        read -rp "hexed-room: close $name ($mb MB)? Unsaved work in it is lost. [y/N] " yes
        [ "$yes" = y ] || continue
        pid=$(pgrep -o -u "$UID" -x "$name") || continue
        f=$(mktemp); cat "/proc/$pid/cmdline" > "$f"; apps+=("$f")
        pkill -TERM -u "$UID" -x "$name"
    done 3< <(ps -u "$UID" -o rss=,comm= | awk -v m="$MIN_MB" '{r=$1; $1=""; sub(/^ /,""); gsub(/ /,"_"); s[$0]+=r} END {for (n in s) if (s[n]/1024 >= m) printf "%d %s\n", s[n]/1024, n}' | sort -rn)
fi

"$H" "$@"
