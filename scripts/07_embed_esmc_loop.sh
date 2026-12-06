#!/usr/bin/env bash
# Run 07_embed_esmc.py in batches of fresh processes until every protein is embedded.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/.venvs/cap6545/bin/python}"
BATCH="${BATCH:-250}"
while true; do
  "$PY" scripts/07_embed_esmc.py --max-proteins "$BATCH" 2>&1 | grep -v -i warn
  code=${PIPESTATUS[0]}
  [ "$code" -eq 3 ] && continue
  exit "$code"
done
