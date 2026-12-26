"""need('VAR'): a machine path from the environment or from local.env (through hexed-env.sh)."""
import os, subprocess, sys
def need(name):
    sh = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hexed-env.sh')
    v = os.environ.get(name) or subprocess.run(['bash', '-c', '. "$1"; printf %s "${!2:-}"', '-', sh, name], capture_output=True, text=True).stdout
    if not v: sys.exit(f'error: {name} is not set. Set it in the environment or in local.env (see local.env.example).')
    return v
