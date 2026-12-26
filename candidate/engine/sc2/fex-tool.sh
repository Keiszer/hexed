#!/bin/bash
# fex-tool.sh TOOL ARGS...: a Hexagon clang command with every step under FEX. X86= (empty) runs it directly.
# "FEX clang" alone is not enough when the driver has more than one step (compile + llvm-mc, or a link): it then
# starts clang -cc1, llvm-mc and hexagon-link as programs of their own, and where qemu-x86_64 is also registered
# with binfmt_misc the kernel gives those to qemu. (-flto, even followed by -fno-lto, switches the Hexagon driver
# to llvm-mc.) So ask the driver for its steps (-###) and start each under FEX; the arguments are the driver's own.
# Anything but one source file with -c, or a link of objects, goes to the plain driver.
X=${X86-/usr/bin/FEX}
[ -n "$X" ] || exec "$@"
src=0; c=0; out=; prev=
for x in "${@:2}"; do
  [ "$prev" != -o ] || out=$x
  case $prev in -o|-MF|-MT|-MQ|-I|-isystem|-include|-mllvm|-x) prev=$x; continue;; esac
  case $x in -c) c=1;; -E|-S|-M|-MM|-v|--version|-\#\#\#|-save-temps*|-x|@*) exec "$X" "$@";; *.c|*.cc|*.cpp|*.cxx|*.s|*.S) src=$((src + 1));; esac
  prev=$x
done
{ [ $c = 1 ] && [ $src = 1 ]; } || { [ $c = 0 ] && [ $src = 0 ]; } || exec "$X" "$@"
# the driver's temporary files (between steps) go to a folder of this call's own
T=$(mktemp -d "${TMPDIR:-/tmp}/fex-tool.XXXXXX") || exit 1
trap 'rm -rf -- "${T:?}"' EXIT
# to a file, not $(...): the first FEX call may start FEXServer, which keeps the pipe open long after the call
"$X" "$@" '-###' > "$T/plan" 2>&1 < /dev/null || { rm -rf -- "${T:?}"; exec "$X" "$@"; }
steps=()
while IFS= read -r l; do
  case $l in ' "'*) steps+=("$l");; *'warning: '*|*'error: '*) printf '%s\n' "$l" >&2;; esac
done < "$T/plan"
[ ${#steps[@]} -gt 0 ] || { rm -rf -- "${T:?}"; exec "$X" "$@"; }
declare -A tmp; given=" $* "; rc=0
for l in "${steps[@]}"; do
  eval "a=(${l//\`/\\\`})"
  for ((i = 1; i < ${#a[@]}; i++)); do
    o=${a[i]}
    if [ -n "${tmp[$o]-}" ]; then a[i]=${tmp[$o]}
    elif [ "${a[i-1]}" = -o ] && [[ $o == "${TMPDIR:-/tmp}"/* && $given != *" $o "* ]]; then tmp[$o]=$T/${o##*/}; a[i]=${tmp[$o]}; fi
  done
  # a step that is a script (a linker shim) starts directly
  m=; IFS= read -r -N 4 m < "${a[0]}" 2>/dev/null
  if [ "$m" = $'\x7fELF' ]; then "$X" "${a[@]}"; else "${a[@]}"; fi || { rc=$?; break; }
done
# like the driver, leave no half-made output behind
[ $rc = 0 ] || rm -f -- ${out:+"$out"}
exit $rc
