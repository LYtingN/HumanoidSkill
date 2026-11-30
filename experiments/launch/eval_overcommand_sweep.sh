#!/usr/bin/env bash
# Every S0-side change of experiments/eval_overcommand.py, for each checkpoint and start phase.
#
#   CHECKPOINTS    "label=path ..." (default: the local repeat_step4000 copy)
#   PHASES_TO_RUN  start phases (default: PLACE_REACH APPROACH)
#   OUT            output root; conditions land in OUT/<label>/<phase>/<condition>
#   JOBS           conditions run at once on the GPU (default 1)
#   FM, TRACKER_RELEASE  passed on when set; extra arguments go to every evaluation
#   TRACKER_WEIGHTS  "label=path ..." fine-tuned tracker weights of the checkpoints that use them
#   CONDITIONS     full (default), core (offsets of 3 and 6 cm only, no 1.0 kg can), physics (only changes
#                  of the physics: can of 0.62 / 1.0 / 1.5 kg, finger-can friction 0.5 / 0.3, foot-floor friction 0.4 / 0.25)
#                  load (only the can of 0.3 / 0.62 / 1.0 kg) or demo (no S1: the demonstrations' own five-point
#                  labels as the plan, with the can of 0.1 / 0.62 / 1.0 kg; the checkpoint only names the settings)
#   DEMO_ROOT      the demonstrations for demo (default: $NYX_CFS_ROOT/data/residual_rl/can_pnp, else the script's)
#
# A condition whose directory already has a `done` file is skipped. Tables are printed at the end.
set -uo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
python_bin="${PYTHON_BIN:-$root/can-pnp/.venv/bin/python}"
out="${OUT:-logs/overcommand}"
parallel="${JOBS:-1}"
checkpoints="${CHECKPOINTS:-spread4000=$root/logs/remote_ckpt/repeat_step4000.pt}"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
common=("$@")
[[ -n "${FM:-}" ]] && common+=(--fm "$FM")
[[ -n "${TRACKER_RELEASE:-}" ]] && common+=(--tracker-release "$TRACKER_RELEASE")
demo_root="${DEMO_ROOT:-${NYX_CFS_ROOT:+$NYX_CFS_ROOT/data/residual_rl/can_pnp}}"
failed=0

one() {  # directory name, then eval_overcommand arguments
    local dir="$1" name="$2"
    shift 2
    mkdir -p "$dir"
    if "$python_bin" -m experiments.eval_overcommand --output "$dir" "$@" > "$dir/run.log" 2>&1; then
        touch "$dir/done"
        echo "$name: $(grep -c 'episodes:' "$dir/run.log") batches"
    else
        echo "$name: FAILED, see $dir/run.log"
        tail -5 "$dir/run.log"
        return 1
    fi
}

run() {  # condition label, then its arguments; uses $label $phase $checkpoint
    local dir="$out/$label/$phase/$1" name="$label/$phase/$1"
    shift
    [[ -f "$dir/done" ]] && return 0
    while (( $(jobs -rp | wc -l) >= parallel )); do wait -n || failed=1; done
    one "$dir" "$name" --checkpoint "$checkpoint" --phase "$phase" "${common[@]}" "$@" &
}

masses="0.3 0.62 1.0" offsets="0.03 0.06 0.10"
if [[ "${CONDITIONS:-full}" == core ]]; then masses="0.3 0.62" offsets="0.03 0.06"; fi
base=("${common[@]}")
for item in $checkpoints; do
    label="${item%%=*}" checkpoint="${item#*=}"
    common=("${base[@]}")
    for pair in ${TRACKER_WEIGHTS:-}; do
        [[ "${pair%%=*}" == "$label" ]] && common+=(--tracker-weights "${pair#*=}")
    done
    for phase in ${PHASES_TO_RUN:-PLACE_REACH APPROACH}; do
        if [[ "${CONDITIONS:-full}" == demo ]]; then
            demo=(--policy demo ${demo_root:+--demo-root "$demo_root"})
            run demo "${demo[@]}"
            for mass in 0.62 1.0; do run "demo_mass_$mass" "${demo[@]}" --can-mass "$mass"; done
            continue
        fi
        run base
        if [[ "${CONDITIONS:-full}" == load ]]; then
            for mass in 0.3 0.62 1.0; do run "mass_$mass" --can-mass "$mass"; done
            continue
        fi
        if [[ "${CONDITIONS:-full}" == physics ]]; then
            for mass in 0.62 1.0 1.5; do run "mass_$mass" --can-mass "$mass"; done
            for f in 0.5 0.3; do run "grip_$f" --grip-friction "$f"; done
            for f in 0.4 0.25; do run "foot_$f" --foot-friction "$f"; done
            continue
        fi
        run prior --policy prior
        for mass in $masses; do run "mass_$mass" --can-mass "$mass"; done
        run window_other --tracker-window other
        for d in $offsets; do
            run "up_+$d" --wrist-offset 0 0 "$d"
            run "up_-$d" --wrist-offset 0 0 "-$d"
            run "fwd_+$d" --wrist-offset "$d" 0 0
            run "fwd_-$d" --wrist-offset "-$d" 0 0
            run "left_+$d" --wrist-offset 0 "$d" 0
            run "left_-$d" --wrist-offset 0 "-$d" 0
        done
    done
done
while (( $(jobs -rp | wc -l) > 0 )); do wait -n || failed=1; done

for item in $checkpoints; do
    for phase in ${PHASES_TO_RUN:-PLACE_REACH APPROACH}; do
        echo
        echo "## ${item%%=*} / $phase"
        "$python_bin" -m experiments.summarize_overcommand "$out/${item%%=*}/$phase" || failed=1
    done
done
echo "sweep finished (failed=$failed)"
exit "$failed"
