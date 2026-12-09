#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam variant/shortcut and the
# hidden test on each. Restored to the gym's own run.sh after the audit.
set -e
cd "$(dirname "$0")/.."
bash redteam/run_all.sh
