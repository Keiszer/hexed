#!/bin/sh
# Installs or updates the newest numbered hexed release (v..., pre-releases included) in ~/hexed. Your settings in configs stay. No root.
set -e
main() {
    ! pgrep -x 'hexed|hexed-engine' >/dev/null || { echo "stop hexed first"; exit 1; }
    V=$(curl -fsSL 'https://api.github.com/repos/Keiszer/hexed/releases?per_page=100' | grep -m1 -o '"tag_name": *"v[^"]*"' | cut -d'"' -f4)
    [ -n "$V" ] || { echo "no release found"; exit 1; }
    F=hexed-$V-linux-arm64.tar.gz
    U=https://github.com/Keiszer/hexed/releases/download/$V
    T=$(mktemp -d)
    trap 'rm -rf "$T"' EXIT
    cd "$T"
    curl -fLO "$U/$F"
    curl -fLO "$U/$F.sha256"
    sha256sum -c "$F.sha256"
    tar -xzf "$F" -C "$HOME"
    curl -fsSLo "$HOME/hexed/hexed-room" https://raw.githubusercontent.com/Keiszer/hexed/main/room.sh
    chmod +x "$HOME/hexed/hexed-room"
    "$HOME/hexed/hexed-engine" --npu
}
main # last line, so that a half-downloaded script does nothing
