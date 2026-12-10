#!/usr/bin/env bash
# run_ablations.sh - run the baseline and then each ablation, one after
# another, each in its own RViz window, so they can be screen-recorded.
#
#   ./scripts/run_ablations.sh [model] [seconds] [targets] [task ...]
#
#   model    23 (default) or 29
#   seconds  how long each run lasts, startup included (default 60;
#            the startup takes ~6 s and each target ~11.5 s)
#   targets  which targets to cycle through, e.g. 1,3,5 (default 1,2,3,4)
#   task     which ablations to run, in order (default: the baseline 'none',
#            then every task).  'none' = nothing switched off.
#            Tasks: swing plane edge face comc elbowdown elbowout keepout wrist
#
# Examples:
#   ./scripts/run_ablations.sh                       # 23 DOF, all ablations
#   ./scripts/run_ablations.sh 29 60 1,2,3 none wrist edge
#   ./scripts/run_ablations.sh 23 40 1 none edge     # just the lean, target 1
#
# Stop early with Ctrl-C (twice: once for the current run, once for the rest).

MODEL=${1:-23}
SECS=${2:-60}
TARGETS=${3:-1,2,3,4}
shift $(( $# < 3 ? $# : 3 ))
if [ $# -gt 0 ]; then
    TASKS=("$@")
else
    TASKS=(none swing plane edge face comc elbowdown elbowout keepout)
    [ "$MODEL" = 29 ] && TASKS+=(wrist)          # straight wrists: 29 DOF only
fi

# The workspace, built and sourced (works from any directory).
source /opt/ros/jazzy/setup.bash
source "$HOME/robotws/install/setup.bash"
unset GTK_PATH      # RViz crashes in the VS Code (snap) terminal otherwise

trap 'echo; echo "Stopped."; exit 130' INT

for TASK in "${TASKS[@]}"; do
    if [ "$TASK" = none ]; then
        TITLE="BASELINE (all tasks on)"
        ABLATE=()
    else
        TITLE="ABLATION: '$TASK' switched off"
        ABLATE=("ablate:=$TASK")
    fi
    echo
    echo "=================================================================="
    echo "  $TITLE   |  G1 $MODEL DOF  |  targets $TARGETS  |  ${SECS} s"
    echo "=================================================================="
    timeout --signal=INT "$SECS" \
        ros2 launch karate body_swing.launch.py \
        model:="$MODEL" targets:="$TARGETS" "${ABLATE[@]}"
    sleep 3                                     # let RViz close before the next
done
echo
echo "All runs done."
