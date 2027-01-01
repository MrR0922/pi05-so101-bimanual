#!/usr/bin/env bash
# Separate task/session; retain the established collection and shutdown path.
set -Eeuo pipefail
exec bash /home/tyler/Documents/ChatGPT/fyp/record_colored_tubes.sh --take-out "$@"
