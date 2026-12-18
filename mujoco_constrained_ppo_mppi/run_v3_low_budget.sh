#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")" && pwd)"
output="$project_dir/results/v3_low_budget_formal"
cd "$project_dir/.."
unset LD_LIBRARY_PATH
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$output/.matplotlib"
source "$project_dir/env_setup.sh"
mkdir -p "$output/calibration"
package=mujoco_constrained_ppo_mppi.scripts

python -m "$package.v3_formal" snapshot
if [[ -f "$project_dir/configs/franka_v3_frozen.yaml" ]]; then
    python -m "$package.v3_scene2" --verify-only
else
    python -m "$package.v3_scene2" --phase isolation > "$output/calibration/isolation.log" 2>&1
    for entry in broad:64 roof:43 inner-edges:36 width:82 spread:84; do
        phase="${entry%:*}"
        limit="${entry#*:}"
        if python -m "$package.v3_scene2" --phase "$phase" --search-limit "$limit" > "$output/calibration/$phase.log" 2>&1; then
            break
        else
            status=$?
            if [[ "$status" != 4 ]]; then
                tail -20 "$output/calibration/$phase.log" >&2
                exit "$status"
            fi
        fi
    done
fi
if [[ ! -f "$project_dir/configs/franka_v3_frozen.yaml" ]]; then
    python -m "$package.v3_scene2" --phase limits > "$output/calibration/limits.log" 2>&1
    python -m "$package.v3_report"
    echo '场景 2 双种子闭环验收未通过，正式矩阵保持 0 局。' >&2
    exit 4
fi

python -m "$package.v3_formal" speed
python -m "$package.v3_formal" run
python -m "$package.v3_formal" summary
python -m "$package.v3_render"
python -m "$package.v3_report"
python -m "$package.v3_formal" verify
