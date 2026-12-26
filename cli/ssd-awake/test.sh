#!/bin/bash
# The helper and its client on a fake copy of the system files: changes, restores, two clients, crashes, and the idle timeout. No root needed.
cd "$(dirname "$0")"; T=$(mktemp -d); bad=0; mkdir -p $T/dev/device/link $T/dev/power; F=(device/link/l1_aspm device/link/l1_1_aspm device/link/l1_2_aspm device/link/l1_2_pcipm power/pm_qos_latency_tolerance_us)
gcc -O2 -Wall -Wextra -Werror -o $T/d ssd_awaked.c || exit 1
cat > $T/c.c <<'C'
#include <stdio.h>
#include <stdlib.h>
#include "ssd_awake.h"
int main(int c, char **v) { (void)c; ssd_path = v[1]; ssd_begin(atof(v[2])); for (int i = 3; i < c; i++) { if (v[i][0] == 'b') printf("%d\n", ssd_busy()); else if (v[i][0] == 'i') ssd_idle(); else usleep((unsigned)(atof(v[i]) * 1e6)); fflush(stdout); } ssd_end(); return 0; }
C
gcc -O2 -Wall -Wextra -Werror -I. -o $T/c $T/c.c -lpthread || exit 1
reset() { echo 1 > $T/dev/${F[0]}; echo 0 > $T/dev/${F[1]}; echo 1 > $T/dev/${F[2]}; echo 1 > $T/dev/${F[3]}; echo 100000 > $T/dev/${F[4]}; }
now() { for f in ${F[@]}; do printf '%s ' "$(cat $T/dev/$f)"; done; }; A="0 0 0 0 0 "; Z="1 0 1 1 100000 "; is() { if [ "$2" == "$3" ]; then echo "ok   $1"; else echo "FAIL $1: want '$2', got '$3'"; bad=1; fi; }
up() { systemd-socket-activate -l $T/s $T/d $T/dev $T/saved 2> $T/err & a=$!; for i in {1..40}; do [ -S $T/s ] && break; sleep .05; done; }
reset; up; $T/c $T/s 0.5 b 0.6 i 1.2 > $T/o & c=$!; sleep .4; is "awake during a request" "$A" "$(now)"; sleep .5; is "still awake just after it" "$A" "$(now)"; sleep .7; is "asleep again while loaded but idle" "$Z" "$(now)"; wait $c; is "client told so" 1 "$(cat $T/o)"
$T/c $T/s 0.6 b i 0.3 b 0.9 i 0.1 > $T/o & c=$!; sleep 1.0; is "a new request stops the timeout" "$A" "$(now)"; wait $c; sleep .1; is "restored at exit" "$Z" "$(now)"
$T/c $T/s -1 b i 0.8 > $T/o & c=$!; sleep .6; is "always: awake while loaded" "$A" "$(now)"; wait $c; sleep .1; is "always: restored at exit" "$Z" "$(now)"
$T/c $T/s -2 b 0.3 > $T/o & c=$!; sleep .2; is "off: untouched" "$Z" "$(now)"; wait $c; is "off: says so" 0 "$(cat $T/o)"
$T/c $T/s 5 b 9 > $T/o & c=$!; $T/c $T/s 5 b 0.4 > /dev/null; is "two clients, one left" "$A" "$(now)"; kill -9 $c; wait $c 2> /dev/null; sleep .1; is "client killed: restored" "$Z" "$(now)"
$T/c $T/s 5 b 1 > /dev/null & c=$!; sleep .3; pkill -9 -f "^$T/d $T/dev"; sleep .1; is "helper killed: still changed" "$A" "$(now)"; $T/d --restore $T/dev $T/saved 2> /dev/null; is "restored by systemd's stop step" "$Z" "$(now)"; wait $c $a 2> /dev/null
rm -f $T/s; up; $T/c $T/s 5 b 9 > /dev/null & c=$!; sleep .3; is "awake once more" "$A" "$(now)"; pkill -TERM -f "^$T/d $T/dev"; sleep .2; is "helper stopped: restored" "$Z" "$(now)"; kill $c $a 2> /dev/null; wait 2> /dev/null
is "no helper installed" 0 "$($T/c $T/none 5 b)"
echo "SSD AWAKE $([ $bad == 0 ] && echo PASS || echo FAIL)"; rm -r "${T:?}"; exit $bad
