#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
# Close this launcher only after its process and login shell have finished.
if [[ "${TERM_PROGRAM:-}" == Apple_Terminal && -t 0 && -t 1 ]]; then
    trap '.venv/bin/python -B terminal_exit.py || true' EXIT
fi
.venv/bin/python -B -u field_start.py "$@"
