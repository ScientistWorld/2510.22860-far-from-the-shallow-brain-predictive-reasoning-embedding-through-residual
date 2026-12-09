#!/bin/bash
# Compute-job entrypoint. During the hardening iteration this runs the audit
# (reference + variants + shortcuts through both evaluators, then the final
# reference-only scoring). See redteam/hardening/audit_job.sh.

set -e

cd "$(dirname "$0")/.."

bash redteam/hardening/audit_job.sh "${AUDIT_MODE:-smoke}"
