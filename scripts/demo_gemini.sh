#!/bin/zsh
# Full demo through the Gemini correction path (opt-in --gemini on both picks; demo_full.sh = the fixed-pose flow).
# Bag: Gemini absolute (+user_adjust) onto bag_grasp2 -> drop into the clear cup; cup: Gemini rim/strip handle model
# onto cup_grasp_a22 -> pour LEFT 120 at the clear cup -> put back. |shift| > 20 mm or no detection -> taught pose.
# Usage: scripts/demo_gemini.sh <bag_run> <cup_run> [--dry-run]     e.g. scripts/demo_gemini.sh B12 A23
set -u
cd "$(dirname "$0")/.."
B=${1:-B12}; A=${2:-A23}; DRY=${3:-}
.venv/bin/python scripts/taught_bag.py --run "$B" --gemini --gemini-fallback-xy=-16.5,-0.5 --grasp-pose bag_grasp2 --axis 75 --sag-ff 14 $DRY
rb=$(python3 -c "import json;print(json.load(open('/tmp/rua-agent/taught/$B/result.json'))['result'])")
echo "CHAIN: $B -> $rb"
case "$rb" in BAG_DROPPED|DRY_OK) ;; *) echo "CHAIN ABORT: $B did not drop the bag ($rb); cup pour NOT started"; exit 1;; esac
sleep 3
.venv/bin/python scripts/taught_cup_to_plate.py --run "$A" --gemini --gemini-max-mm 10 --grasp-pose cup_grasp_a22 --lift-test --pour-ccw 120 --pour-left-mm 20 $DRY
ra=$(python3 -c "import json;print(json.load(open('/tmp/rua-agent/taught/$A/result.json'))['result'])")
echo "CHAIN: $A -> $ra"
[ "$ra" = POURED_AND_RETURNED ] || [ "$ra" = DRY_OK ]
