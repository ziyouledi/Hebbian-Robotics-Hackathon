#!/bin/zsh
# Full demo through the Gemini correction path (opt-in --gemini on both picks; demo_full.sh = the fixed-pose flow).
# Bag: Gemini absolute (+user_adjust) onto bag_grasp2 -> drop into the clear cup; cup: Gemini rim/strip handle model
# onto cup_grasp_a22 -> pour LEFT 120 at the clear cup -> put back. |shift| > cap or no detection -> taught pose.
# Clear cup: Gemini vs motions/gemini_calib/reference_clear.json -> bag DROP + cup POUR follow it (abort if not found / >60 mm).
# --lean: <=3 fine steps at each grasp and at the put-back. See docs/gemini_calibration.md.
# Autonomous recovery (bounded): BAG_MISSED -> re-detect + 3 mm lower, <=2 retries; cup NO-GO close -> re-detect, <=2
# retries; doubtful grip (carry drop) -> cup already put back by the script -> re-detect + re-grasp once.
# Usage: scripts/demo_gemini.sh <bag_run> <cup_run> [--dry-run]     e.g. scripts/demo_gemini.sh B13 A24
set -u
cd "$(dirname "$0")/.."
B=${1:-B13}; A=${2:-A24}; DRY=${3:-}
res() { python3 -c "import json;print(json.load(open('/tmp/rua-agent/taught/$1/result.json'))['result'])"; }

# pre-flight bag detection (arm parked): its shift is the fallback if Gemini fails at grasp time (same run, < 60 s old)
# B14: detections need a clear overview -> park the (empty) arm at home first
.venv/bin/python scripts/park_home.py $DRY || { echo "CHAIN ABORT: could not park"; exit 1; }
# B14 lesson: never fall back to the old fixed spot. No pre-flight shift -> no fallback (a Gemini failure aborts the pick).
pf=$(.venv/bin/python scripts/gemini_calib.py --target bag --mode absolute --apply-max-mm ${BAG_CAP:-30} --timeout 30 2>/dev/null | tee /dev/stderr | sed -n 's/^FLAGS --shift-xy=//p')
PFT=$(date +%s)
if [ -n "$pf" ]; then FBARG=(--gemini-fallback-xy=$pf --gemini-fallback-time $PFT); else FBARG=(); fi
echo "PRE-FLIGHT bag shift: ${pf:-none (no fallback)}"
for k in 0 1 2; do
  RB=$B; [ $k -gt 0 ] && RB=${B}r$k
  .venv/bin/python scripts/taught_bag.py --run "$RB" --gemini --gemini-max-mm ${BAG_CAP:-30} --gemini-clear --lean ${FBARG[@]} ${=BAG_EXTRA:-} \
    --grasp-pose bag_grasp2 --axis 75 --sag-ff 14 --grasp-dz $(( -3 * k )) $DRY
  rb=$(res $RB); echo "CHAIN: $RB -> $rb"
  [ "$rb" = BAG_MISSED ] && { echo "RECOVERY: bag missed -> re-detect, grasp $(( 3 * (k + 1) )) mm lower"; sleep 2; continue; }
  break
done
case "$rb" in BAG_DROPPED|DRY_OK) ;; *) echo "CHAIN ABORT: bag not dropped ($rb); cup pour NOT started"; exit 1;; esac
sleep 3

doubt=0
for k in 0 1 2 3; do
  RA=$A; [ $k -gt 0 ] && RA=${A}r$k
  .venv/bin/python scripts/taught_cup_to_plate.py --run "$RA" --gemini --gemini-clear --lean --gemini-max-mm ${CUP_CAP:-20} \
    --grasp-pose cup_grasp_a22 --pour-ccw 120 --pour-left-mm 20 --pour-adjust-fwd 40 --pour-adjust-left 20 --upright-check $DRY
  ra=$(res $RA); echo "CHAIN: $RA -> $ra"
  case "$ra" in
    *NO-GO*) [ $k -lt 2 ] && { echo "RECOVERY: weak/empty cup close -> re-detect handle, retry"; sleep 2; continue; } ;;
    NOT_POURED_DOUBTFUL_GRIP_RETURNED) [ $doubt -eq 0 ] && { doubt=1; echo "RECOVERY: doubtful grip, cup put back -> re-grasp once"; sleep 2; continue; } ;;
  esac
  break
done
[ "$ra" = POURED_AND_RETURNED ] || [ "$ra" = DRY_OK ]
