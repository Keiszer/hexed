#!/bin/bash
# sudo bash install.sh [remove]: installs (or removes) the helper that lets the engine keep the SSD awake while a request runs.
# It adds one small program and two systemd units. The socket belongs to the user who called sudo.
set -euo pipefail; cd "$(dirname "$0")"; [[ $EUID == 0 ]] || { echo "run this with sudo"; exit 2; }
L=/usr/local/libexec/ssd_awaked; Y=/etc/systemd/system; D=/sys/class/nvme/nvme0
if [[ ${1:-} == remove ]]; then systemctl disable --now ssd-awake.socket || true; systemctl stop ssd-awake.service || true; rm -f $Y/ssd-awake.{socket,service} $L; systemctl daemon-reload; echo "removed; the SSD's own sleep settings are back"; exit 0; fi
[[ -n ${SUDO_USER:-} && $SUDO_USER != root ]] || { echo "run this with sudo from your own account"; exit 2; }
[[ -e $D/device/link/l1_aspm ]] || { echo "no switchable SSD link at $D"; exit 2; }
t=$(mktemp -d); trap 'rm -r "$t"' EXIT; gcc -O2 -Wall -Wextra -o "$t/d" ssd_awaked.c; install -D -o root -g root -m 755 "$t/d" $L; command -v restorecon > /dev/null && restorecon $L
cat > $Y/ssd-awake.socket <<U
[Unit]
Description=Keep the SSD awake while a program holds a connection
[Socket]
ListenStream=/run/ssd-awake.sock
SocketUser=$SUDO_USER
SocketMode=0600
[Install]
WantedBy=sockets.target
U
cat > $Y/ssd-awake.service <<U
[Unit]
Description=Keep the SSD awake while a program holds a connection
Requires=ssd-awake.socket
[Service]
ExecStart=$L $D /run/ssd-awake/saved
ExecStopPost=$L --restore $D /run/ssd-awake/saved
RuntimeDirectory=ssd-awake
NoNewPrivileges=yes
ProtectHome=yes
ProtectSystem=strict
PrivateNetwork=yes
RestrictAddressFamilies=AF_UNIX
U
systemctl daemon-reload; systemctl enable --now ssd-awake.socket; echo "installed; remove with: sudo bash $PWD/install.sh remove"
