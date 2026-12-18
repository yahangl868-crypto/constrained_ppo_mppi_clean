"""冻结场景几何、原生接触及球串包络验收。"""
import argparse
import copy
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from scipy.optimize import least_squares

from ..envs.franka_model import BODY_NAMES, PANDA, fit_capsule, geom_vertices
from ..envs.franka_v2 import DEFAULT_V2, FrankaV2, load_config
from ..geometry import sphere_sdf as sdf
from ..geometry.franka_spheres import fit_robot, unit_vectors
from .common import require_cuda, write_csv, write_json
from .v2_runner import OUT


def straight_ik(task, joints):
    """以线性关节路径为弱参考，沿末端线段求连续位置 IK。"""
    model = task.model
    data = mujoco.MjData(model)
    lower, upper = model.jnt_range.T
    a = task.pose(joints[0])[0]
    b = task.pose(joints[-1])[0]
    positions = np.linspace(a, b, len(joints))
    found = [joints[0]]
    errors = []
    weight = .00045
    for i, (target, reference) in enumerate(zip(positions[1:-1], joints[1:-1]), 1):
        def residual(q):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            return np.r_[data.site_xpos[task.site_id] - target, weight * (q - reference)]

        def derivative(q):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            jacobian = np.empty((3, model.nv))
            mujoco.mj_jacSite(model, data, jacobian, None, task.site_id)
            return np.r_[jacobian, weight * np.eye(7)]

        warm = np.clip(found[-1] + joints[i] - joints[i - 1], lower + 1e-9, upper - 1e-9)
        result = least_squares(residual, warm, jac=derivative, bounds=(lower, upper),
                               max_nfev=120, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        found.append(result.x)
        errors.append(np.linalg.norm(result.fun[:3]))
    return np.array([*found, joints[-1]]), max(errors)


def check_sdf():
    z = jnp.zeros(3)
    rows = [(sdf.signed_box(z, .1, jnp.ones(3)), -1.1),
            (sdf.signed_box(jnp.array([2., 2., 0.]), .1, jnp.ones(3)), np.sqrt(2) - .1),
            (sdf.sphere_box(jnp.array([0., 2., 0.]), .1, z, jnp.array([1.5, .5, .5]),
                            jnp.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])), .4),
            (sdf.signed_cylinder(jnp.array([.1, .0, .0]), .1, .5, 1.), -.5),
            (sdf.signed_cylinder(jnp.array([.8, 0, 1.4]), .1, .5, 1.), .4),
            (sdf.signed_sphere(jnp.array([.12, 0., 0.]), .1, .2), -.18),
            (sdf.sphere_plane(jnp.array([0., 0., .05]), .1, jnp.array([0., 0., 1.]), 0.), -.05)]
    np.testing.assert_allclose([a for a, _ in rows], [b for _, b in rows], atol=5e-7)
    return len(rows)


def scope_per_body():
    official = mujoco.MjModel.from_xml_path(str(PANDA))
    directions = unit_vectors()
    rows = []
    for row in fit_robot().reports:
        name = row['连杆']
        ids = np.flatnonzero((official.geom_bodyid == official.body(name).id) & (official.geom_group == 3))
        parts = [geom_vertices(official, i) for i in ids]
        cloud = np.concatenate(parts)
        support = (cloud @ directions.T).max(axis=0)
        capsules = [fit_capsule(part) for part in (parts if name == 'link5' else [cloud])]
        before = np.max([np.maximum(a @ directions.T, b @ directions.T) + r for a, b, r in capsules], axis=0) - support
        rows.append({**row, '旧胶囊同口径P95毫米': float(np.percentile(before, 95) * 1000),
                     '旧胶囊同口径最大毫米': float(before.max() * 1000)})
    return rows


def rolling_witness(task):
    reference = np.asarray([task.start, *task.scene['verification_waypoints'], task.goal_reference])
    task.reset(0)
    gap = float('inf')
    steps = 0
    for start, end in zip(reference, reference[1:]):
        for progress in np.linspace(0., 1., 56):
            blend = 3 * progress**2 - 2 * progress**3
            transition = task.step_true(start + blend * (end - start))
            gap = min(gap, transition.clearance)
            steps += 1
            if transition.contact:
                return gap, steps, False
    return gap, steps, transition.success


def swept_config(config, index):
    checked = copy.deepcopy(config)
    for obstacle in checked['scenes'][index]['obstacles']:
        if 'motion' in obstacle:
            motion = obstacle.pop('motion')
            obstacle['size'][0] += motion['amplitude']
    return checked


def check_scene(config, index, preview=False):
    task = FrankaV2(config, index)
    scene = task.scene
    series = np.linspace(task.start, task.goal_reference, 301)
    straight, error = straight_ik(task, series)
    limits = task.model.jnt_range.T
    assert np.all(series >= limits[0]) and np.all(series <= limits[1])
    assert error <= .001
    q_changes = int(np.sum(np.abs(task.start - task.goal_reference) > .075))
    start_tip, start_gap = task.pose(task.start)
    end_tip, end_gap = task.pose(task.goal_reference)
    if 'goal_site' in scene:
        assert np.linalg.norm(end_tip - scene['goal_site']) < .001
    a = min(task.pose(q, x * 2.)[1] for q, x in zip(series, np.linspace(0, 1, len(series))))
    b = min(task.pose(q, x * 2.)[1] for q, x in zip(straight, np.linspace(0, 1, len(straight))))
    phase_min = min(task.pose(q, t)[1] for q in (task.start, task.goal_reference) for t in np.linspace(0, 7.5, 81))
    row = {'场景': scene['name'], '起点原生净空毫米': start_gap * 1000, '目标原生净空毫米': end_gap * 1000,
           '起终点历时最小净空毫米': phase_min * 1000, '末端起点坐标': start_tip.tolist(), '末端目标坐标': end_tip.tolist(),
           '末端直线长度米': float(np.linalg.norm(start_tip - end_tip)), '变化超过0.075弧度关节数': q_changes,
           '关节直线最小净空毫米': a * 1000, '末端直线最小净空毫米': b * 1000, '连续逆运动学最大残差毫米': error * 1000}
    if preview:
        return row
    reference = np.asarray([task.start, *scene['verification_waypoints'], task.goal_reference])
    line = np.concatenate([np.linspace(a, b, 101) for a, b in zip(reference, reference[1:])]).astype(np.float32)
    swept = FrankaV2(swept_config(config, index), index)
    tips, gaps = swept._batch_geometry(line, jnp.zeros(len(line)))
    swept_gap = float(gaps.min().block_until_ready())
    native_gap, steps, arrived = rolling_witness(task)
    assert phase_min >= .045 and q_changes >= 4, row
    assert a <= -.035 and b <= -.035, row
    assert swept_gap > 0 and native_gap > 0 and arrived, (scene['name'], swept_gap, native_gap, arrived)
    row.update({'参考包络最小净空毫米': 1000 * swept_gap, '参考原生闭环最小净空毫米': 1000 * native_gap,
                '参考原生闭环步数': steps, '参考闭环到达': arrived,
                '参考绕行末端长度米': float(np.linalg.norm(np.diff(np.asarray(tips), axis=0), axis=-1).sum())})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_V2)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--preview', action='store_true')
    options = parser.parse_args()
    devices = require_cuda()
    count = check_sdf()
    config = load_config(options.config)
    results = []
    for i in range(len(config['scenes'])):
        record = check_scene(config, i, options.preview)
        results.append(record)
        print(record, flush=True)
    table = options.output / 'tables'
    table.mkdir(parents=True, exist_ok=True)
    write_csv(table / ('开发净空.csv' if options.preview else '场景几何核验.csv'), results)
    if not options.preview:
        write_csv(table / '球串包络核验.csv', scope_per_body())
        write_json(options.output / '几何验收.json', {'解析检查数': count, '球体数': len(fit_robot().radii),
                   '运动连杆自碰筛选对': len(fit_robot().body_pairs), '设备': list(map(repr, devices)), '场景': results})


if __name__ == '__main__':
    main()
