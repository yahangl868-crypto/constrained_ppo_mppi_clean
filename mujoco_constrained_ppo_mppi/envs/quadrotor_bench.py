"""官方 Skydio X2 悬停基准，保留三维代价与净空扩展入口。"""
import jax.numpy as jnp
import mujoco
import numpy as np

from .base_task import ASSETS, BaseTask, Evaluation, Rollouts, Transition
from .mjx_engine import mjx_rollout


class QuadrotorBench(BaseTask):
    def __init__(self, substeps=2):
        path = ASSETS / 'skydio_x2' / 'scene.xml'
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.substeps = substeps
        self.dt = self.model.opt.timestep * substeps
        self.action_low = self.model.actuator_ctrlrange[:, 0].astype(np.float32)
        self.action_high = self.model.actuator_ctrlrange[:, 1].astype(np.float32)
        self.hover_key = self.model.key('hover').id
        self.hover = self.model.key_ctrl[self.hover_key].astype(np.float32)
        self.target = self.model.key_qpos[self.hover_key, :3].astype(np.float32)
        self.floor_allowance = 0.005  # 机体底部相对于自由关节原点的保守余量
        self.reset(0)
        self._predict = mjx_rollout(self.model, self.data, substeps)

    def state(self):
        return self.data.qpos.astype(np.float32), self.data.qvel.astype(np.float32)

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.hover_key)
        self.data.qpos[:2] += rng.uniform(-0.005, 0.005, 2)
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def nominal_action(self, state):
        return jnp.asarray(self.hover)

    def clearance(self, qpos):
        """扩展穿障任务时，在这里加入三维障碍与机体净空。"""
        return qpos[..., 2] - self.floor_allowance

    def step_true(self, action):
        self.data.ctrl[:] = np.clip(action, self.action_low, self.action_high)
        minimum, contact = np.inf, False
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            minimum = min(minimum, float(self.clearance(self.data.qpos)))
            contact |= any(c.dist <= 0 for c in self.data.contact)
        mujoco.mj_forward(self.model, self.data)
        q, v = self.state()
        success = np.linalg.norm(q[:3] - self.target) < 0.04 and np.linalg.norm(v) < 0.2
        return Transition((q, v), minimum, contact or minimum <= 0, success)

    def rollout_batch(self, state, actions):
        q, v = self._predict(*state, jnp.clip(actions, self.action_low, self.action_high))
        return Rollouts(q[:, :, -1], v[:, :, -1], q[:, :, -1, :3], self.clearance(q).min(axis=-1))

    def evaluate_rollouts(self, rollouts, actions):
        error = jnp.linalg.norm(rollouts.site - self.target, axis=-1)
        task = error.mean(axis=-1) + 4 * error[:, -1] + 0.01 * jnp.mean((actions - self.hover)**2, axis=(-1, -2))
        return Evaluation(task, rollouts.clearance)
