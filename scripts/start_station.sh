#!/usr/bin/env bash
# Start the RUA 0.1.11 station for the physical SO-101, following rua-hackathon-skill:
# shared arm registry, wrist camera, LiveKit credentials from the project's .livekit.env (gitignored).
# Usage: scripts/start_station.sh [extra rua serve args...]
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUA_CHECKOUT="${RUA_CHECKOUT:-$HOME/tools/rua-0.1.11}"
ARM_CONFIGS="${ARM_CONFIGS:-$HOME/tools/so101-arm-configs}"
RUA_VERSION="${RUA_VERSION:-0.1.11}"
WRIST_CAMERA="${WRIST_CAMERA:-0}"

if [[ -f "$PROJECT_DIR/.livekit.env" ]]; then
  set -a; . "$PROJECT_DIR/.livekit.env"; set +a
  echo "LiveKit: using credentials from .livekit.env (${LIVEKIT_URL%%.*}...)"
else
  echo "LiveKit: no .livekit.env; falling back to the lk CLI default project"
fi

cd "$RUA_CHECKOUT"
exec uvx --from "hebbian-rua==$RUA_VERSION" rua serve \
  --so101-config-directory "$ARM_CONFIGS" \
  --camera "wrist=$WRIST_CAMERA" "$@"
