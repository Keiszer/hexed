#!/bin/sh
# npu-power.sh: lets hexed's monitor show how many watts the NPU draws. Optional; hexed runs just as fast without it.
#   sh npu-power.sh show            the udev rule it would install; changes nothing, needs no root
#   sudo sh npu-power.sh install    installs the rule and applies it now
#   sudo sh npu-power.sh remove     takes it away again
# It opens one file for reading, for one group: the energy counter of the NPU (zone "nsp" of the kernel's qcom-spel driver). Linux keeps
# such counters for root, because exact power readings can tell something about what other programs do.
# The group is fastrpc if you are in it (it gives access to the NPU already), otherwise your own private group; NPU_GROUP=NAME sets another.
set -eu
R=/etc/udev/rules.d/71-hexed-npu-power.rules; do_what=${1:-show}; me=${SUDO_USER:-$(id -un)}
case $do_what in show|install|remove) ;; *) sed -n '3,5s/^# *//p' "$0"; exit 2;; esac
zone=; for z in /sys/class/powercap/qcom-spel:*; do [ -e "$z/name" ] && [ "$(cat "$z/name")" = nsp ] && zone=$z; done
[ -n "$zone" ] || { echo "This system has no energy counter for the NPU (driver qcom-spel), so there is nothing to install."; exit 1; }
[ "$do_what" = show ] || [ "$(id -u)" = 0 ] || { echo "Please run it with sudo."; exit 1; }
if [ "$do_what" = remove ]; then
    rm -f "$R"; udevadm control --reload; chown root:root "$zone/energy_uj"; chmod 0400 "$zone/energy_uj"
    echo "Removed. Only root can read the counter again."; exit
fi
if [ -n "${NPU_GROUP:-}" ]; then g=$NPU_GROUP
elif id -nG "$me" | tr ' ' '\n' | grep -qx fastrpc; then g=fastrpc
elif [ "$me" != root ] && [ "$(id -gn "$me")" = "$me" ]; then g=$me
else echo "Which group may read it? Run it again with NPU_GROUP=NAME after sudo."; exit 1; fi
case $g in *[!A-Za-z0-9._-]*|'') echo "Not a group name: $g"; exit 1;; esac
getent group "$g" > /dev/null || { echo "There is no group $g."; exit 1; }
rule="ACTION==\"add\", SUBSYSTEM==\"powercap\", KERNEL==\"qcom-spel:*\", ATTR{name}==\"nsp\", RUN+=\"/usr/bin/chgrp $g /sys%p/energy_uj\", RUN+=\"/usr/bin/chmod 0440 /sys%p/energy_uj\""
if [ "$do_what" = show ]; then echo "$rule"; exit; fi
umask 022; printf '# hexed: the group %s may read the energy counter of the NPU. Made by npu-power.sh; "remove" takes it away.\n%s\n' "$g" "$rule" > "$R"
if command -v restorecon > /dev/null; then restorecon "$R" || true; fi
udevadm control --reload; udevadm trigger --action=add "$(readlink -f "$zone")"; udevadm settle
case $(stat -c '%G %a' "$zone/energy_uj") in "$g 440") echo "Done: the group $g may read the NPU's energy counter. hexed shows the watts by itself.";; *) echo "The rule is installed, but did not work: $(ls -l "$zone/energy_uj")"; exit 1;; esac
