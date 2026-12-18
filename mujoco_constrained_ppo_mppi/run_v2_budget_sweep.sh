#!/usr/bin/env bash
set -eo pipefail
project_dir="$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")" && pwd)"
cd "$project_dir/.."
source "$project_dir/env_setup.sh"
export MPLCONFIGDIR="$project_dir/results/v2_budget_sweep/.matplotlib"
package=mujoco_constrained_ppo_mppi.scripts
python -m "$package.v2_geometry_check"
python -m "$package.v2_runner" --calibrate --label 冻结验收 --calibration-methods '普通 MPPI' '三轮退火 MPPI' '原静态加权单轮约束 PPO-MPPI' '内循环原始-对偶增广拉格朗日约束 PPO-MPPI' '安全优先切换式约束 PPO-MPPI'
python -m "$package.v2_summary" --calibration "$project_dir/results/v2_budget_sweep/calibration/冻结验收"
python -m "$package.v2_speed"
python -m "$package.v2_runner"
python -m "$package.v2_summary"
python -m "$package.v2_render"
python -m "$package.v2_report"
