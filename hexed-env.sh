# Sourced by the build and test scripts: machine paths come from the environment or from an untracked local.env
# (another file: HEXED_ENV=/path). See local.env.example. "need VAR..." stops with a message if VAR is unset.
HEXED_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEXED_ENV=${HEXED_ENV:-$HEXED_ROOT/local.env}
if [ -f "$HEXED_ENV" ]; then . "$HEXED_ENV"; fi
: "${FEX_MNT:=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/llama-x86root}" "${HEXED_DSP_LOCK:=$HOME/hexdsp.lock}"
export HEXED_ROOT HEXED_ENV FEX_MNT HEXED_DSP_LOCK
need() { local v; for v in "$@"; do
    if [ -z "${!v:-}" ]; then echo "error: $v is not set. Set it in the environment or in $HEXED_ENV (see local.env.example)." >&2; exit 2; fi
    export "$v"; done; }
