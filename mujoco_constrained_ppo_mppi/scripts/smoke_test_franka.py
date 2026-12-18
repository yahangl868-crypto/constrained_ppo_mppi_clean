"""检查解析净空、三套场景的参考绕行与单局校准。"""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from ..envs.franka_avoidance import DEFAULT_CONFIG, FrankaAvoidance, load_config
from ..geometry import capsule_sdf as sdf
from ..planners import SWITCHING, Planner
from .common import RESULTS, require_cuda, write_json
from .run_pilot_benchmark import run_episode


def check_sdf():
    a = jnp.array([-2., .90, 0.])
    b = jnp.array([2., .90, 0.])
    zero = jnp.zeros(3)
    tests = (
        (sdf.capsule_box(a, b, .20, jnp.ones(3)), -.30),
        (sdf.capsule_box(a + jnp.array([0., 1., 0.]), b + jnp.array([0., 1., 0.]), .20, jnp.ones(3)), .70),
        (sdf.capsule_box(zero, zero, .20, jnp.ones(3)), -1.20),
        (sdf.capsule_cylinder(a, b, .20, 1., 1.), -.30),
        (sdf.capsule_cylinder(a + jnp.array([0., 0., 1.3]), b + jnp.array([0., 0., 1.3]), .20, 1., 1.), .10),
        (sdf.capsule_cylinder(jnp.array([0., 0., -2.]), jnp.array([0., 0., 2.]), .20, 1., 1.), -1.20),
        (sdf.capsule_cylinder(zero, zero, .20, 1., 1.), -1.20),
        (sdf.capsule_sphere(a, b, .20, zero, 1.), -.30),
        (sdf.capsule_plane(a, b, .20, jnp.array([0., 0., 1.]), -.5), .30),
        (sdf.capsule_capsule(a, b, .20, jnp.array([0., 0., 0.]), jnp.array([0., 2., 0.]), .20), -.40),
    )
    for actual, expected in tests:
        np.testing.assert_allclose(actual, expected, atol=2e-6)
    return len(tests)


def geometry_test(task):
    scene = task.scene
    points = [scene['start'], *scene['waypoints'], scene['goal']]
    detour = np.concatenate([np.linspace(a, b, 301) for a, b in zip(points, points[1:])])
    direct = np.linspace(points[0], points[-1], len(detour))
    _, gap_detour = task.geometry_batch(detour)
    _, gap_direct = task.geometry_batch(direct)
    minimum, shortcut = float(gap_detour.min()), float(gap_direct.min())
    if minimum <= 0.005 or shortcut >= 0:
        raise AssertionError(f"{scene['name']} 的绕行净空 {minimum:.4f}，直达净空 {shortcut:.4f} 米")
    q = detour[::31]
    tip, _ = task.geometry_batch(q)
    tip_true = []
    for row in q:
        task.data.qpos[:] = row
        mujoco.mj_forward(task.model, task.data)
        tip_true.append(task.data.site_xpos[task.site_id].copy())
    error = float(np.max(np.linalg.norm(np.asarray(tip) - tip_true, axis=-1)))
    if error > 2e-6:
        raise AssertionError(f'前向运动学偏差 {error:.7f} 米')
    return {'场景': scene['name'], '起点净空（米）': float(gap_detour[0]), '目标净空（米）': float(gap_detour[-1]),
            '直达最小净空（米）': shortcut, '绕行最小净空（米）': minimum, '绕行离散样点数': len(detour),
            '末端 MuJoCo 与 JAX 最大偏差（米）': error}


def replay_reference(task):
    task.reset(0)
    points = np.array([task.scene['start'], *task.scene['waypoints'], task.scene['goal']])
    t = np.linspace(0, 1, 66)
    progress = (3 * t**2 - 2 * t**3)[:, None]
    path = np.concatenate([a + progress * (b - a) for a, b in zip(points, points[1:])])
    clearance = np.inf
    for action in np.r_[path, np.tile(task.goal, (15, 1))]:
        transition = task.step_true(action)
        clearance = min(clearance, transition.clearance)
        if transition.contact:
            raise AssertionError(f"{task.scene['name']} 的参考动作发生真实碰撞，净空 {clearance:.4f} 米")
    if not transition.success:
        raise AssertionError(f"{task.scene['name']} 的参考动作未满足到达和速度阈值")
    return float(clearance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, default=RESULTS / 'smoke')
    args = parser.parse_args()
    device = require_cuda()
    checked = check_sdf()
    config = load_config(args.config)
    rows = []
    args.output.mkdir(parents=True, exist_ok=True)
    for i, scene in enumerate(config['scenes']):
        task = FrankaAvoidance(config, i, config['experiment']['backend'])
        row = geometry_test(task)
        row['参考动作执行最小净空（米）'] = replay_reference(task)
        if i == 0:
            result, raw = run_episode(task, Planner(task, config['planner'], SWITCHING), 0)
            row['单局校准方法'] = SWITCHING
            row['单局校准结局'] = result
            row['单局校准最小净空（米）'] = float(np.min(raw['clearance']))
            np.savez_compressed(args.output / 'episode.npz', **raw)
        rows.append(row)
        print(scene['name'], '几何与参考执行通过', flush=True)
        jax.clear_caches()
    write_json(args.output / 'verification.json', {'设备': list(map(repr, device)), '几何解析样例': checked, '场景': rows})


if __name__ == '__main__':
    main()
