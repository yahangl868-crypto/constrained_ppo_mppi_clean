"""Franka 的全身避障、7 轴执行和两套批量预测。"""
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import yaml

from ..geometry import capsule_sdf as sdf
from .base_task import BaseTask, Evaluation, Rollouts, Transition
from .franka_model import BODY_NAMES, build_franka, rotation

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'franka_avoidance.yaml'


def multiply(a, b):
    return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)


def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding='utf-8') as source:
        return yaml.safe_load(source)


def estimate_servo(model, low, high, start, goal, stride):
    """用独立命令辨识饱和位置伺服器在短步长内的响应。"""
    rng = np.random.default_rng(724)
    data = mujoco.MjData(model)
    dt = model.opt.timestep * stride
    max_error = model.actuator_forcerange[:, 1] / model.actuator_gainprm[:, 0]
    brake = -model.actuator_biasprm[:, 2] / model.actuator_gainprm[:, 0]
    records = []
    for _ in range(512):
        center = start + rng.random() * (goal - start)
        q = np.clip(center + rng.normal(0, .22, 7), low + .04, high - .04)
        v = rng.uniform(-2.4, 2.4, 7)
        action = np.clip(q + rng.normal(0, .29, 7), low, high)
        mujoco.mj_resetData(model, data)
        data.qpos[:], data.qvel[:], data.ctrl[:] = q, v, action
        mujoco.mj_forward(model, data)
        gravity_error = -data.qfrc_bias / model.actuator_gainprm[:, 0]
        error = action - q + gravity_error
        drive = np.clip(error - brake * v, -max_error, max_error)
        mujoco.mj_step(model, data, nstep=stride)
        records.append((v, drive, np.clip(error / brake, -4, 4), (data.qpos - q) / dt, data.qvel.copy()))
    velocity, drive, target, qdot, next_velocity = np.asarray(records).transpose(1, 0, 2)
    parameters = np.empty((7, 3, 2))
    for j in range(7):
        features = np.stack((velocity[:, j], drive[:, j] / max_error[j], target[:, j]), axis=-1)
        outputs = np.stack((qdot[:, j], next_velocity[:, j]), axis=-1)
        parameters[j] = np.linalg.lstsq(features, outputs, rcond=None)[0]
    return tuple(jnp.asarray(value, dtype=jnp.float32) for value in (parameters, max_error, brake))


class FrankaAvoidance(BaseTask):
    def __init__(self, config, scene_index, backend='servo'):
        self.config = config
        self.scene = config['scenes'][scene_index]
        self.backend = backend
        self.start = np.array(self.scene['start'], dtype=np.float32)
        self.goal = np.array(self.scene['goal'], dtype=np.float32)
        p = config['physics']
        self.table = p['table_z']
        self.substeps = p['substeps']
        self.stride = p['geometry_stride']
        if self.substeps % self.stride:
            raise ValueError('控制周期必须由整数个几何采样周期组成。')
        self.dt = p['timestep'] * self.substeps
        self.model, capsules, pairs = build_franka(self.scene['obstacles'], self.table, [0, 0, 0], p['timestep'])
        self.data = mujoco.MjData(self.model)
        self.action_low = self.model.actuator_ctrlrange[:, 0].astype(np.float32)
        self.action_high = self.model.actuator_ctrlrange[:, 1].astype(np.float32)
        q_limits = self.model.jnt_range.astype(np.float32)
        self.q_low, self.q_high = jnp.asarray(q_limits[:, 0]), jnp.asarray(q_limits[:, 1])
        self._body_ids = [self.model.body(name).id for name in BODY_NAMES]
        self._positions = jnp.asarray(self.model.body_pos[self._body_ids], dtype=jnp.float32)
        self._rotations = jnp.asarray(np.stack([rotation(self.model.body_quat[i]) for i in self._body_ids]), dtype=jnp.float32)
        self._shape_bodies = jnp.array([item[0] for item in capsules])
        self._a, self._b, self._radius = (jnp.asarray(value, dtype=jnp.float32) for value in zip(*(item[2:] for item in capsules)))
        self._pairs = pairs
        self._collision_ids = frozenset(self.model.geom(item[1]).id for item in capsules)
        self._obstacles = {}
        for kind in ('box', 'cylinder', 'sphere'):
            obstacles = [obs for obs in self.scene['obstacles'] if obs['type'] == kind]
            if obstacles:
                self._obstacles[kind] = tuple(jnp.asarray([obs[key] for obs in obstacles], dtype=jnp.float32)
                                              for key in ('center', 'size'))
        self.site_id = self.model.site('tool_center').id
        self.data.qpos[:] = self.goal
        mujoco.mj_forward(self.model, self.data)
        self.goal_site = self.data.site_xpos[self.site_id].copy().astype(np.float32)
        self.model.geom('目标').pos[:] = self.goal_site
        self._batch_geometry = jax.jit(self.geometry)
        self._prediction_model, _, _ = build_franka([], self.table, [0, 0, 0], p['timestep'])
        self._prediction_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        if backend == 'servo':
            self._servo_params = estimate_servo(self._prediction_model, self.action_low, self.action_high,
                                                np.array(config['calibration']['start']), np.array(config['calibration']['goal']),
                                                self.stride)
        elif backend == 'mjx':
            from .mjx_engine import mjx_rollout

            self._mjx = mjx_rollout(self._prediction_model, mujoco.MjData(self._prediction_model), self.substeps)
        else:
            raise ValueError(f'未知预测后端 {backend}')

    def fk(self, q):
        """读取编译模型的零位局部变换，以关节顺序展开 FK。"""
        cos, sin = jnp.cos(q), jnp.sin(q)
        zeros, ones = jnp.zeros_like(q), jnp.ones_like(q)
        rz = jnp.stack((cos, -sin, zeros, sin, cos, zeros, zeros, zeros, ones), -1).reshape(*q.shape, 3, 3)
        translation = [jnp.broadcast_to(self._positions[0], (*q.shape[:-1], 3))]
        rotations = [jnp.broadcast_to(self._rotations[0], (*q.shape[:-1], 3, 3))]
        for index in range(1, len(BODY_NAMES)):
            parent = min(index - 1, 8)
            p, r = translation[parent], rotations[parent]
            translation.append(p + multiply(r, self._positions[index]))
            local = multiply(self._rotations[index], rz[..., index - 1, :, :]) if index < 8 else self._rotations[index]
            rotations.append(multiply(r, local))
        return jnp.stack(translation, -2), jnp.stack(rotations, -3)

    def geometry(self, q):
        positions, rotations = self.fk(q)
        site = positions[..., 8, :] + multiply(rotations[..., 8, :, :], jnp.array([0, 0, .106], dtype=q.dtype))
        p, r = positions[..., self._shape_bodies, :], rotations[..., self._shape_bodies, :, :]
        a = p + multiply(r, self._a[..., None])[..., 0]
        b = p + multiply(r, self._b[..., None])[..., 0]
        left, right = self._pairs
        own = sdf.capsule_capsule(a[..., left, :], b[..., left, :], self._radius[left],
                                  a[..., right, :], b[..., right, :], self._radius[right])
        clearance = jnp.minimum(own.min(axis=-1), sdf.capsule_plane(a, b, self._radius, jnp.array([0., 0., 1.]), self.table).min(axis=-1))
        for kind, (center, size) in self._obstacles.items():
            aa, bb, radius = a[..., :, None, :] - center, b[..., :, None, :] - center, self._radius[:, None]
            if kind == 'box':
                gap = sdf.capsule_box(aa, bb, radius, size)
            elif kind == 'sphere':
                gap = sdf.capsule_sphere(aa, bb, radius, jnp.zeros(3), size[:, 0])
            else:
                gap = sdf.capsule_cylinder(aa, bb, radius, size[:, 0], size[:, 1])
            clearance = jnp.minimum(clearance, gap.min(axis=(-1, -2)))
        return site, clearance

    def geometry_batch(self, q):
        return self._batch_geometry(jnp.asarray(q, dtype=jnp.float32))

    def reset(self, seed):
        mujoco.mj_resetData(self.model, self.data)
        rng = np.random.default_rng(seed)
        self.data.qpos[:] = self.start + rng.uniform(-1, 1, 7) * self.config['experiment']['reset_jitter']
        self.data.ctrl[:] = self.data.qpos
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def state(self):
        return self.data.qpos.astype(np.float32), self.data.qvel.astype(np.float32)

    def nominal_action(self, state):
        return jnp.asarray(state[0])

    def sampling_proposal(self, state, mean):
        config = self.config['task']
        distance = jnp.linalg.norm(state[0] - self.goal)
        proximity = jnp.clip((config['goal_proposal_radius'] - distance) / config['goal_proposal_span'], 0, 1)
        blend = config['goal_proposal_blend'] * proximity
        scale = 1 - (1 - config['goal_proposal_min_noise']) * proximity
        return (1 - blend) * mean + blend * self.goal, scale

    def step_true(self, action):
        self.data.ctrl[:] = np.clip(action, self.action_low, self.action_high)
        states = []
        contact = False
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            states.append(self.data.qpos.copy())
            contact |= any(c.dist <= 0 and (c.geom1 in self._collision_ids or c.geom2 in self._collision_ids)
                           for c in self.data.contact)
        mujoco.mj_forward(self.model, self.data)
        _, clearance = self.geometry_batch(np.array(states))
        minimum = float(jnp.min(clearance))
        tolerance = self.config['task']
        success = (np.linalg.norm(self.data.site_xpos[self.site_id] - self.goal_site) <= tolerance['goal_tolerance']
                   and np.linalg.norm(self.data.qpos - self.goal) <= tolerance['posture_tolerance']
                   and np.linalg.norm(self.data.qvel) <= tolerance['settle_velocity'])
        return Transition(self.state(), minimum, contact or minimum <= 0, success)

    def _servo(self, state, actions):
        q, v = state
        q = jnp.broadcast_to(q, actions[:, 0].shape)
        v = jnp.broadcast_to(v, q.shape)
        parameters, max_error, brake = self._servo_params
        dt = self.model.opt.timestep * self.stride

        def control_step(carry, action):
            def servo_step(carry, _):
                q, v = carry
                error = action - q
                drive = jnp.clip((error - brake * v) / max_error, -1, 1)
                features = jnp.stack((v, drive, jnp.clip(error / brake, -4, 4)), -1)
                response = jnp.einsum('nif,ifo->nio', features, parameters)
                next_q = jnp.clip(q + dt * response[..., 0], self.q_low, self.q_high)
                next_v = jnp.where(next_q == q + dt * response[..., 0], response[..., 1], 0)
                return (next_q, next_v), (next_q, next_v)

            return jax.lax.scan(servo_step, carry, None, length=self.substeps // self.stride)

        return tuple(jnp.transpose(x, (2, 0, 1, 3)) for x in jax.lax.scan(control_step, (q, v), actions.swapaxes(0, 1))[1])

    def rollout_batch(self, state, actions):
        actions = jnp.clip(actions, self.action_low, self.action_high)
        if self.backend == 'servo':
            q, v = self._servo(state, actions)
        else:
            q, v = self._mjx(*state, actions)
            q, v = q[:, :, self.stride - 1::self.stride], v[:, :, self.stride - 1::self.stride]
        site, clearance = self.geometry(q)
        return Rollouts(q[:, :, -1], v[:, :, -1], site[:, :, -1], clearance.min(axis=-1))

    def evaluate_rollouts(self, rollouts, actions):
        config = self.config['task']
        site_error = jnp.linalg.norm(rollouts.site - self.goal_site, axis=-1)
        posture_error = jnp.mean((rollouts.qpos - self.goal)**2, axis=-1)
        effort = jnp.mean((actions - rollouts.qpos)**2, axis=(-1, -2))
        change = jnp.mean(jnp.diff(actions, axis=1)**2, axis=(-1, -2))
        task = (config['tracking'] * site_error.mean(axis=-1) + config['terminal'] * site_error[:, -1]
                + config['posture'] * posture_error.mean(axis=-1) + config['terminal_posture'] * posture_error[:, -1]
                + config['effort'] * effort + config['smoothness'] * change)
        return Evaluation(task, rollouts.clearance)
