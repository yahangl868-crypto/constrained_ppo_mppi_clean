"""分离校准与正式试验，按冻结矩阵逐组落盘。"""
import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from ..envs.franka_v2 import DEFAULT_V2, FrankaV2, load_config
from ..planners import ANNEALED, DUAL, METHODS, SWITCHING
from ..planners.v2_constraints import (ESS_LAST, RISK_INITIAL, RISK_LAST, RISK_SELECTED, SAFETY_UPDATES,
                                      SELECTED, TANGENT_DIAGNOSTIC_START, TOTAL_UPDATES)
from ..planners.v2_planner import V2Planner
from .common import RESULTS, require_cuda, write_csv, write_json

OUT = RESULTS / 'v2_budget_sweep'


def run_episode(task, planner, seed, *, replay_tangent=False):
    c = task.config['experiment']
    state = task.reset(seed)
    before = task.native_clearance()
    qpos, qvel = [state[0]], [state[1]]
    site = [task.data.site_xpos[task.site_id].copy()]
    clearance, controls, diagnostics, times, loop_times = [before], [], [], [], []
    physical_times = [0.]
    inputs = [] if replay_tangent else None
    mean, key = planner.initial_mean(state), jax.random.key(seed)
    jax.block_until_ready(planner.plan(state, mean, jax.random.fold_in(key, 0)))
    outcome, held = '超时', 0
    for i in range(c['max_steps']):
        draw_key = jax.random.fold_in(key, i)
        if inputs is not None:
            inputs.append((state, mean, draw_key))
        start = perf_counter()
        command, mean, info = planner.plan(state, mean, draw_key)
        command.block_until_ready()
        applied = np.asarray(command)
        times.append((perf_counter() - start) * 1000)
        after = task.step_true(applied)
        loop_times.append((perf_counter() - start) * 1000)
        state = after.state
        qpos.append(state[0])
        qvel.append(state[1])
        site.append(task.data.site_xpos[task.site_id].copy())
        clearance.append(after.clearance)
        controls.append(applied)
        diagnostics.append(np.asarray(info))
        physical_times.append(float(state[2]))
        if after.contact:
            outcome = '碰撞'
            break
        held = held + 1 if after.success else 0
        if held == c['goal_hold_steps']:
            outcome = '成功'
            break
    if inputs is not None:
        replay = np.stack([np.asarray(planner.tangent_telemetry(*args)) for args in inputs])
        diagnostics = np.concatenate((diagnostics, replay[:, TANGENT_DIAGNOSTIC_START:]), axis=1)
    return outcome, dict(qpos=qpos, qvel=qvel, site=site, clearance=clearance, action=controls, diagnostic=diagnostics,
                         plan_ms=times, loop_ms=loop_times, physical_time=physical_times, site_goal=task.goal_site, dt=task.dt)


def read_rows(file):
    with file.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def median(values):
    return float(np.median(values)) if len(values) else ''


def episode_row(task, method, budget, total, seed, outcome, record, path):
    diagnostic = np.asarray(record['diagnostic'])
    length = len(record['plan_ms'])
    dynamic = method in (DUAL, SWITCHING)
    return {'场景': task.scene['name'], '方法': method, '单轮预算': budget, '每步总前向数': total, '种子': seed,
            '结局': outcome, '控制步': length, '时长秒': record['physical_time'][-1],
            '初始真实净空毫米': record['clearance'][0] * 1000,
            '执行后最小真实净空毫米': np.min(record['clearance'][1:]) * 1000,
            '最终末端误差毫米': np.linalg.norm(record['site'][-1] - record['site_goal']) * 1000,
            '规划P50毫秒': np.percentile(record['plan_ms'], 50), '规划P90毫秒': np.percentile(record['plan_ms'], 90),
            '末步ESS占比中位数%': median(diagnostic[:, ESS_LAST]) if dynamic else '',
            '第0点回选占比%': 100 * np.mean(diagnostic[:, SELECTED] == 0) if dynamic else '',
            '保命或增广触发控制步占比%': 100 * np.mean(diagnostic[:, SAFETY_UPDATES] > 0) if dynamic else '',
            '轨迹': path.as_posix()}


def run_matrix(config, output, seeds, budgets, scene_indices, methods):
    output.mkdir(parents=True, exist_ok=True)
    (output / 'trajectories').mkdir(exist_ok=True)
    episode_file = output / 'episodes.csv'
    rows = read_rows(episode_file) if episode_file.exists() else []
    existing = {(row['场景'], row['方法'], int(row['单轮预算']), int(row['种子'])) for row in rows}
    for index in scene_indices:
        task = FrankaV2(config, index)
        for budget in budgets:
            for method in methods:
                todo = [seed for seed in seeds if (task.scene['name'], method, budget, seed) not in existing]
                if not todo:
                    continue
                planner = V2Planner(task, config['planner'], method, budget)
                for seed in todo:
                    result, record = run_episode(task, planner, seed)
                    path = Path('trajectories') / f'场景{index + 1}-预算{budget}-方法{METHODS.index(method) + 1}-种子{seed}.npz'
                    np.savez_compressed(output / path, **record)
                    row = episode_row(task, method, budget, planner.total_rollouts, seed, result, record, path)
                    rows.append(row)
                    staging = episode_file.with_suffix('.csv.tmp')
                    write_csv(staging, rows)
                    staging.replace(episode_file)
                    print(f"{len(rows)} · {task.scene['name']} · {method} · N={budget} · 种子 {seed} · {result} · "
                          f"{row['控制步']} 步 · 净空 {row['执行后最小真实净空毫米']:.1f} mm · "
                          f"末端误差 {row['最终末端误差毫米']:.1f} mm · ESS {row['末步ESS占比中位数%']}", flush=True)
        jax.clear_caches()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_V2)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--label', default='验收')
    parser.add_argument('--calibration-budgets', nargs='+', type=int, default=[128, 256])
    parser.add_argument('--calibration-scenes', nargs='+', type=int, default=[1, 2, 3])
    parser.add_argument('--calibration-methods', nargs='+', choices=METHODS, default=[SWITCHING, DUAL])
    args = parser.parse_args()
    devices = require_cuda()
    config = load_config(args.config)
    c = config['experiment']
    assert not set(c['seeds']) & set(c['calibration_seeds'])
    if args.calibrate:
        if not set(args.calibration_budgets) <= set(c['budgets']):
            parser.error('校准预算须来自四档正式预算。')
        output = args.output / 'calibration' / args.label
        seeds, budgets = c['calibration_seeds'], args.calibration_budgets
        scenes = [i - 1 for i in args.calibration_scenes]
        methods = tuple(args.calibration_methods)
    else:
        if args.config.resolve() != DEFAULT_V2.resolve():
            parser.error('正式矩阵必须使用冻结配置。')
        output = args.output
        seeds, budgets = list(range(10, 20)), [64, 128, 256, 512]
        assert c['seeds'] == seeds and c['budgets'] == budgets and len(config['scenes']) == 3
        scenes, methods = tuple(range(3)), METHODS
    output.mkdir(parents=True, exist_ok=True)
    original = args.config.read_bytes()
    stored = output / '运行配置.yaml'
    if stored.exists() and stored.read_bytes() != original:
        raise ValueError(f'输出目录的配置已经冻结 {stored}')
    stored.write_bytes(original)
    rows = run_matrix(config, output, seeds, budgets, scenes, methods)
    expected = len(seeds) * len(budgets) * len(scenes) * len(methods)
    assert len(rows) == expected
    write_json(output / 'manifest.json', {'局数': len(rows), '方法': list(methods), '种子': seeds, '预算': budgets,
                                        '配置 SHA-256': hashlib.sha256(original).hexdigest(), '场景': [config['scenes'][i]['name'] for i in scenes],
                                        '设备': list(map(repr, devices)), '正式矩阵': not args.calibrate})


if __name__ == '__main__':
    main()
