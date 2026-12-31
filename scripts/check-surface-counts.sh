#!/usr/bin/env bash
# Compare the counts and upcoming sessions a README states with what ml4trading.io serves.
#
#   scripts/check-surface-counts.sh                    # the root README
#   scripts/check-surface-counts.sh README.md ...      # READMEs with an offerings block
#   scripts/check-surface-counts.sh --counts-only ...  # READMEs without one
#
# Exit 0: everything found agrees. 1: something has drifted. 2: something could not be
# compared, which includes a missing README, a failed fetch and a figure the site no
# longer renders; any drift found beside it is still listed. Runs on a schedule (.github/workflows/surface-counts.yml) and in no
# required check, because it reads two live sites.
set -euo pipefail
exec "${PYTHON:-python3}" "$(dirname "${BASH_SOURCE[0]}")/check_surface_counts.py" "$@"
