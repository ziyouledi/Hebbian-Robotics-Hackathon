#!/bin/zsh
# Full demo: B (coffee bag -> clear cup) then A (black cup pour LEFT 120 at the clear cup, put back).
# Usage: scripts/demo_full.sh <bag_run> <cup_run> [--dry-run]     e.g. scripts/demo_full.sh B2 A12
set -u
cd "$(dirname "$0")/.."
B=${1:-B2}; A=${2:-A12}; DRY=${3:-}
.venv/bin/python scripts/taught_bag.py --run "$B" ${=BAG_ARGS:-} $DRY
rb=$(python3 -c "import json;print(json.load(open('/tmp/rua-agent/taught/$B/result.json'))['result'])")
echo "CHAIN: $B -> $rb"
case "$rb" in BAG_DROPPED|DRY_OK) ;; *) echo "CHAIN ABORT: $B did not drop the bag ($rb); cup pour NOT started"; exit 1;; esac
sleep 3
.venv/bin/python scripts/taught_cup_to_plate.py --run "$A" --grasp-pose cup_grasp_a10 --shift-right-mm -5 --lift-test --pour-ccw 120 --pour-left-mm 10 --fast --pour-speed 20 --first-pause 1 --pour-hold 1.5 $DRY
ra=$(python3 -c "import json;print(json.load(open('/tmp/rua-agent/taught/$A/result.json'))['result'])")
echo "CHAIN: $A -> $ra"
[ "$ra" = POURED_AND_RETURNED ] || [ "$ra" = DRY_OK ]
