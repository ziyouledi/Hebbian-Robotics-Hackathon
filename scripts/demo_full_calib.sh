#!/bin/zsh
# demo_full.sh + a Gemini CALIBRATION step (scripts/gemini_calib.py) before each pick. demo_full.sh stays the proven flow.
# Usage: CALIB=log|apply|off scripts/demo_full_calib.sh <bag_run> <cup_run> [--dry-run]     e.g. CALIB=apply scripts/demo_full_calib.sh B7 A19
#   log (default): run Gemini, print + log the CALIB line, do NOT shift.  apply: pass the emitted shift flags to the pick.
#   CALIB_MODE=relative (default; vs saved reference frame) | absolute (bias-corrected Gemini 3D vs taught pose,
#   motions/ovcal/gemini_bias.json).  e.g. CALIB=log CALIB_MODE=absolute scripts/demo_full_calib.sh B8 A20 --dry-run
#   Gemini failure / timeout (10 s) -> no shift, the demo continues.
set -u
cd "$(dirname "$0")/.."
B=${1:-B2}; A=${2:-A12}; DRY=${3:-}; CALIB=${CALIB:-log}; CALIB_MODE=${CALIB_MODE:-relative}
calib() {   # $1 = bag|cup -> echoes the flags to use (empty unless CALIB=apply and APPLY)
  [ "$CALIB" = off ] && return 0
  local out f
  out=$(.venv/bin/python scripts/gemini_calib.py --target "$1" --mode "$CALIB_MODE" --timeout 10 2>&1) || true
  print -r -- "$out" | grep -E '^(CALIB|WARN)' >&2
  f=$(print -r -- "$out" | sed -n 's/^FLAGS //p' | tail -1)
  if [ "$CALIB" = apply ]; then print -r -- "$f"; else [ -n "$f" ] && echo "CALIB=log: NOT applying $f" >&2; fi
  return 0
}
BF=$(calib bag); echo "CHAIN: bag calib flags [${BF}]"
.venv/bin/python scripts/taught_bag.py --run "$B" ${=BAG_ARGS:---grasp-pose bag_grasp2 --axis 75 --sag-ff 14} ${=BF} $DRY
rb=$(python3 -c "import json;print(json.load(open('/tmp/rua-agent/taught/$B/result.json'))['result'])")
echo "CHAIN: $B -> $rb"
case "$rb" in BAG_DROPPED|DRY_OK) ;; *) echo "CHAIN ABORT: $B did not drop the bag ($rb); cup pour NOT started"; exit 1;; esac
sleep 3
CF=$(calib cup); echo "CHAIN: cup calib flags [${CF}]"
.venv/bin/python scripts/taught_cup_to_plate.py --run "$A" --grasp-pose cup_grasp_a16 --lift-test --pour-ccw 120 --pour-left-mm 20 --dip-mm 0 ${=CF} $DRY
ra=$(python3 -c "import json;print(json.load(open('/tmp/rua-agent/taught/$A/result.json'))['result'])")
echo "CHAIN: $A -> $ra"
[ "$ra" = POURED_AND_RETURNED ] || [ "$ra" = DRY_OK ]
