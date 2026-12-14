#!/usr/bin/env bash
set -euo pipefail
root=/home/jsoule/Documents/CORA
run="$root/outputs/brasier-external-recovery-orchestrator-20261205"
while [[ ! -f "$run/complete" ]]; do
  if ! systemctl --user is-active --quiet cora-brasier-incident-recovery-20261205.service; then
    echo 'Recovery ended without completion; no clarified report produced.' >&2
    exit 1
  fi
  sleep 30
done
exec "$root/.venv/bin/python" "$root/scripts/clarify_brasier_incident_report.py"
