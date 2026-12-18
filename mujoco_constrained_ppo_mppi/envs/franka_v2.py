"""Franka v2 纯末端位置避障，球串批量预测和原生网格执行。"""
from itertools import product
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from ..geometry import sphere_sdf as sdf
from ..geometry.franka_spheres import fit_robot
from .base_task import BaseTask, Evaluation, Rollouts, Transition
from .franka_avoidance import FrankaAvoidance, estimate_servo, load_config, multiply
from .franka_model import BODY_NAMES, rotation
from .franka_v2_model import build_model, moving_centers

DEFAULT_V2 = Path(__file__).resolve().parents[1] / 'configs/franka_v2_frozen.yaml'


@lru_cache(maxsize=4)
def shared_servo(timestep, stride):
    model, _ = build_model({'obstacles': []}, {'timestep': timestep, 'table_z': -.16})
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    low, high = model.actuator_ctrlrange.T
    # 固定辨识采样域，既不依赖场景，也不依赖任务目标。
    a = np.array([-1.30, -.58, 0., -2.14, 0., 1.67, -.10])
    b = np.array([1.35, .34, .10, -1.65, .10, 2.08, .50])
    return estimate_servo(model, low, high, a, b, stride)


class FrankaV2(BaseTask):
    # 复用同一 Panda 关节运动学及辨识动力学。
    fk = FrankaAvoidance.fk
    _servo = FrankaAvoidance._servo

    def __init__(self, config, index):
        self.config = config
        self.scene = config['scenes'][index]
        self.start = np.asarray(self.scene['start'], dtype=float)
        self.goal_reference = np.asarray(self.scene['goal_reference'], dtype=float)
        physics = config['physics']
        self.substeps, self.stride = physics['substeps'], physics['servo_stride']
        self.table = physics['table_z']
        self.dt = physics['timestep'] * self.substeps
        self.model, self.mesh_ids = build_model(self.scene, physics)
        self.data = mujoco.MjData(self.model)
        self.site_id = self.model.site('tool_center').id
        self.robot_ids = [self.model.body(name).id for name in BODY_NAMES]
        self.action_low, self.action_high = self.model.actuator_ctrlrange.astype(np.float32).T
        self.q_low, self.q_high = jnp.asarray(self.model.jnt_range.T, dtype=jnp.float32)
        self._positions = jnp.asarray(self.model.body_pos[self.robot_ids], dtype=jnp.float32)
        matrices = np.stack([rotation(self.model.body_quat[i]) for i in self.robot_ids])
        self._rotations = jnp.asarray(matrices, dtype=jnp.float32)
        self.spheres = fit_robot()
        self._sphere_body = jnp.asarray(self.spheres.body)
        self._centers = jnp.asarray(self.spheres.centers, dtype=jnp.float32)
        self._rad = jnp.asarray(self.spheres.radii, dtype=jnp.float32)
        self._base_middle = jnp.asarray(self.spheres.base_box.mean(axis=0), dtype=jnp.float32)
        self._base_size = jnp.asarray(np.diff(self.spheres.base_box, axis=0)[0] / 2, dtype=jnp.float32)
        self._base_spheres = np.flatnonzero(np.isin(self.spheres.body, [b for a, b in self.spheres.body_pairs if a == 0]))
        sphere_pairs = [(i, j) for a, b in self.spheres.body_pairs if a != 0
                        for i, j in product(np.flatnonzero(self.spheres.body == a), np.flatnonzero(self.spheres.body == b))]
        self._self_a, self._self_b = map(jnp.asarray, np.asarray(sphere_pairs).T)
        self._self_radii = self._rad[self._self_a] + self._rad[self._self_b]
        self._native_pairs()
        self._obstacle_buffers()
        self._static_base_gap = self._static_base_clearance()
        self.data.qpos[:] = self.goal_reference
        mujoco.mj_kinematics(self.model, self.data)
        self.goal_site = np.asarray(self.scene.get('goal_site', self.data.site_xpos[self.site_id]), dtype=np.float32)
        self.model.geom('目标').pos[:] = self.goal_site
        self._servo_params = shared_servo(physics['timestep'], self.stride)
        self._batch_geometry = jax.jit(self.geometry)

    def _native_pairs(self):
        self.external_ids = [self.model.geom('桌面').id] + [self.model.geom(f'障碍{i}').id for i in range(len(self.scene['obstacles']))]
        robots = tuple(geom for link in self.mesh_ids for geom in link)
        pairs = list(product(robots, self.external_ids))
        pairs.extend((g, h) for i, j in self.spheres.body_pairs for g, h in product(self.mesh_ids[i], self.mesh_ids[j]))
        self._pair_a, self._pair_b = np.array(pairs).T
        self._plane_pairs = self._pair_b == self.external_ids[0]
        self._radius_a = self.model.geom_rbound[self._pair_a]
        self._radius_sum = self._radius_a + self.model.geom_rbound[self._pair_b]
        self._robot_native = frozenset(robots)

    def _obstacle_buffers(self):
        self._static = {}
        moving = []
        mocap = []
        for i, obstacle in enumerate(self.scene['obstacles']):
            if 'motion' in obstacle:
                m = obstacle['motion']
                axis = np.asarray(m['axis'], dtype=float)
                moving.append((obstacle['center'], axis / np.linalg.norm(axis), m['amplitude'], m['speed'], m['phase']))
                mocap.append((self.model.body(f'往返体{i}').mocapid[0], obstacle['size'][0], i))
        for kind in ('box', 'cylinder', 'sphere'):
            group = [o for o in self.scene['obstacles'] if 'motion' not in o and o['type'] == kind]
            if group:
                centers = jnp.asarray([o['center'] for o in group], dtype=jnp.float32)
                sizes = jnp.asarray([o['size'] for o in group], dtype=jnp.float32)
                angles = np.array([o.get('yaw', 0.) for o in group])
                cs, sn = np.cos(angles), np.sin(angles)
                rotations = np.array([[[c, -s, 0], [s, c, 0], [0, 0, 1]] for c, s in zip(cs, sn)])
                self._static[kind] = (centers, sizes, jnp.asarray(rotations, dtype=jnp.float32), bool(np.any(angles)))
        self._mocap = np.array([x[0] for x in mocap], dtype=int)
        self.moving_geom_ids = tuple(self.external_ids[x[2] + 1] for x in mocap)
        self._moving_rad = jnp.asarray([x[1] for x in mocap], dtype=jnp.float32)
        self._motion_cpu = tuple(np.asarray(x, dtype=float) for x in zip(*moving))
        self._motion = tuple(jnp.asarray(x, dtype=jnp.float32) for x in self._motion_cpu)

    def _static_base_clearance(self):
        mujoco.mj_kinematics(self.model, self.data)
        ids = [g for g in self.external_ids if g not in self.moving_geom_ids]
        return min(mujoco.mj_geomDistance(self.model, self.data, a, b, 3., None) for a, b in product(self.mesh_ids[0], ids))

    def update_mocap(self, time):
        if self._mocap.size:
            self.data.mocap_pos[self._mocap] = moving_centers(np.asarray(time), *self._motion_cpu, np)

    def sphere_positions(self, q):
        body, rot = self.fk(q)
        centers = body[..., self._sphere_body, :] + multiply(rot[..., self._sphere_body, :, :], self._centers[..., None])[..., 0]
        tip = body[..., 8, :] + multiply(rot[..., 8, :, :], jnp.array([0, 0, .106], dtype=q.dtype))
        return tip, centers

    def geometry(self, q, time):
        tip, centers = self.sphere_positions(q)
        self_gap = sdf.norm(centers[..., self._self_a, :] - centers[..., self._self_b, :]) - self._self_radii
        base = sdf.signed_box(centers[..., self._base_spheres, :] - self._base_middle,
                              self._rad[self._base_spheres], self._base_size)
        table = centers[..., 2] - self.table - self._rad
        minimum = jnp.minimum(jnp.minimum(self_gap.min(axis=-1), base.min(axis=-1)), table.min(axis=-1))
        minimum = jnp.minimum(minimum, self._static_base_gap)
        radius = self._rad[:, None]
        for kind, (p, size, rot, obb) in self._static.items():
            relative = centers[..., :, None, :] - p
            if kind == 'box':
                relative = jnp.einsum('...soi,oij->...soj', relative, rot) if obb else relative
                gap = sdf.signed_box(relative, radius, size)
            elif kind == 'cylinder':
                gap = sdf.signed_cylinder(relative, radius, size[:, 0], size[:, 1])
            else:
                gap = sdf.signed_sphere(relative, radius, size[:, 0])
            minimum = jnp.minimum(minimum, gap.min(axis=(-2, -1)))
        if self._mocap.size:
            p = moving_centers(time, *self._motion, jnp)
            gap = sdf.signed_sphere(centers[..., :, None, :] - p[..., None, :, :], radius, self._moving_rad)
            base_motion = sdf.signed_box(p - self._base_middle, self._moving_rad, self._base_size)
            minimum = jnp.minimum(minimum, jnp.minimum(gap.min(axis=(-2, -1)), base_motion.min(axis=-1)))
        return tip, minimum

    def native_clearance(self):
        positions = self.data.geom_xpos
        delta = positions[self._pair_a] - positions[self._pair_b]
        lower = np.linalg.norm(delta, axis=1) - self._radius_sum
        lower[self._plane_pairs] = delta[self._plane_pairs, 2] - self._radius_a[self._plane_pairs]
        # 原生几何查询。外接球下界已超过当前最近接触时才略过远距离对。
        best = 3.
        for i in np.argsort(lower):
            if lower[i] >= best:
                break
            gap = mujoco.mj_geomDistance(self.model, self.data, self._pair_a[i], self._pair_b[i], best if best > 0 else 3., None)
            best = min(best, gap)
        return best

    def pose(self, q, time=0.):
        self.data.qpos[:] = q
        self.data.time = time
        self.update_mocap(time)
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site_id].copy(), self.native_clearance()

    def state(self):
        return self.data.qpos.astype(np.float32), self.data.qvel.astype(np.float32), np.float32(self.data.time)

    def reset(self, seed):
        mujoco.mj_resetData(self.model, self.data)
        rng = np.random.default_rng(seed)
        self.data.qpos[:] = self.start + rng.uniform(-1, 1, 7) * self.config['experiment']['reset_jitter']
        self.data.ctrl[:] = self.data.qpos
        self.update_mocap(self.data.time)
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def nominal_action(self, state):
        return jnp.asarray(state[0])

    def step_true(self, action):
        self.data.ctrl[:] = np.clip(action, self.action_low, self.action_high)
        minimum, collision = np.inf, False
        for _ in range(self.substeps):
            self.update_mocap(self.data.time)
            mujoco.mj_step(self.model, self.data)
            for pair in self.data.contact:
                if pair.dist <= 0 and (pair.geom1 in self._robot_native or pair.geom2 in self._robot_native):
                    minimum = min(minimum, pair.dist)
                    collision = True
            self.update_mocap(self.data.time)
            mujoco.mj_kinematics(self.model, self.data)
            minimum = min(minimum, self.native_clearance())
            if collision or minimum <= 0.:
                break
        success = np.linalg.norm(self.data.site_xpos[self.site_id] - self.goal_site) <= self.config['task']['goal_tolerance']
        return Transition(self.state(), minimum, collision or minimum <= 0., bool(success))

    def rollout_batch(self, state, actions):
        actions = jnp.clip(actions, self.action_low, self.action_high)
        q, v = self._servo(state[:2], actions)
        # 一次几何求值对应控制周期结束，批次时间与真实物理时钟对齐。
        q, v = q[:, :, -1], v[:, :, -1]
        times = state[2] + (1 + jnp.arange(actions.shape[1], dtype=q.dtype)) * self.dt
        tip, clearance = self.geometry(q, times)
        return Rollouts(q, v, tip, clearance)

    def evaluate_rollouts(self, rollouts, actions):
        c = self.config['task']
        error = jnp.linalg.norm(rollouts.site - self.goal_site, axis=-1)
        velocity = jnp.mean(rollouts.qvel**2, axis=(-1, -2))
        smoothness = jnp.mean(jnp.diff(actions, axis=1)**2, axis=(-1, -2))
        task = c['tracking'] * error.mean(axis=-1) + c['terminal'] * error[:, -1]
        task += c['velocity'] * velocity + c['smoothness'] * smoothness
        return Evaluation(task, rollouts.clearance)
