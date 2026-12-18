"""冻结 H/预算上的完整同步 GPU 计时。"""
from pathlib import Path
from time import perf_counter
import argparse

import jax
import jax.numpy as jnp
import numpy as np

from ..envs.franka_v2 import DEFAULT_V2, FrankaV2, load_config
from ..planners import METHODS
from ..planners.v2_planner import V2Planner
from .common import require_cuda, write_csv
from .v2_runner import OUT, read_rows


def measure(fn, n=17):
    for _ in range(4):
        jax.block_until_ready(fn())
    result = []
    for _ in range(n):
        start = perf_counter()
        jax.block_until_ready(fn())
        result.append((perf_counter() - start) * 1000)
    return np.percentile(result, [50, 90])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_V2)
    parser.add_argument('--output', type=Path, default=OUT)
    options = parser.parse_args()
    devices = require_cuda()
    config = load_config(options.config)
    rows = []
    benchmark = options.output / 'tables' / 'GPU单步测速.csv'
    for index, scene in enumerate(config['scenes']):
        task = FrankaV2(config, index)
        state = jax.device_put(task.reset(config['experiment']['calibration_seeds'][0]))
        key = jax.random.key(0)
        for budget in config['experiment']['budgets']:
            for i, method in enumerate(METHODS):
                planner = V2Planner(task, config['planner'], method, budget)
                mean = planner.initial_mean(state)
                if i == 0:
                    knots = planner.sample(mean, key, 1.)[0]
                    rollout = jax.jit(task._servo)(state[:2], planner.spline.decode(knots))[0]
                    q = rollout[:, :, -1]
                    tick = state[2] + (1 + jnp.arange(q.shape[1], dtype=q.dtype)) * task.dt
                    geometry = jax.jit(task.geometry)
                    g50, g90 = measure(lambda: geometry(q, tick))
                p50, p90 = measure(lambda: planner.plan(state, mean, key))
                row = {'场景': scene['name'], '方法': method, '单轮预算': budget, '每步总前向数': planner.total_rollouts,
                       'H': config['planner']['horizon'], '每控制步预测几何检查': 1, '纯几何单批P50毫秒': g50,
                       '纯几何单批P90毫秒': g90, '完整规划P50毫秒': p50, '完整规划P90毫秒': p90,
                       '设备': repr(devices[0])}
                rows.append(row)
                print(scene['name'], method, budget, f'热计划 {p50:.3f}/{p90:.3f} ms', flush=True)
        jax.clear_caches()
    write_csv(benchmark, rows)
    geometry = read_rows(options.output / 'tables' / '球串包络核验.csv')
    fields = ['类别', *list(geometry[0]), *list(rows[0])]
    combined = []
    for label, records in (('球串拟合核验', geometry), ('RTX 5090 同步单步', rows)):
        for record in records:
            combined.append({key: label if key == '类别' else record.get(key, '') for key in fields})
    write_csv(options.output / 'tables' / 'speed_and_geometry_check.csv', combined)


if __name__ == '__main__':
    main()
