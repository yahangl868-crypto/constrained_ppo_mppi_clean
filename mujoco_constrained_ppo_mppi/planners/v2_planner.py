"""Franka v2 的公平独立采样入口。"""
import jax
import jax.numpy as jnp

from . import ANNEALED, DUAL, METHODS, ORDINARY, STATIC, SWITCHING, mppi_baselines
from .spline import Spline
from .v2_constraints import normalized_ledgers, optimize


class V2Planner:
    def __init__(self, task, config, method, budget, *, collect_tangent=False):
        if method not in METHODS or budget <= 0:
            raise ValueError(f'方法或预算无效 {method} {budget}')
        self.task, self.config, self.method, self.budget = task, config, method, budget
        self.spline = Spline(config['horizon'], config['knots'])
        self.low, self.high = jnp.asarray(task.action_low), jnp.asarray(task.action_high)
        self.sigma = jnp.asarray(config['noise_std'], dtype=jnp.float32)
        self.plan = jax.jit(self._plan)
        if collect_tangent:
            if method != SWITCHING:
                raise ValueError('切向诊断仅适用于安全优先切换式约束 PPO-MPPI。')
            self.tangent_telemetry = jax.jit(self._tangent_telemetry)

    @property
    def total_rollouts(self):
        return self.budget * (len(self.config['anneal_std']) if self.method == ANNEALED else 1)

    def initial_mean(self, state):
        return jnp.tile(self.task.nominal_action(state), (self.spline.knots, 1))

    def sample(self, mean, key, scale):
        noise = jax.random.normal(key, (self.budget, *mean.shape), dtype=mean.dtype)
        knots = jnp.clip(mean + scale * self.sigma * noise, self.low, self.high)
        return knots, noise

    def evaluate(self, state, knots):
        actions = self.spline.decode(knots)
        return self.task.evaluate_rollouts(self.task.rollout_batch(state, actions), actions)

    def _plan(self, state, mean, key):
        with jax.default_matmul_precision('highest'):
            return self._update(state, mean, key)

    def _tangent_telemetry(self, state, mean, key):
        with jax.default_matmul_precision('highest'):
            return self._update(state, mean, key, collect_tangent=True)[2]

    def _update(self, state, mean, key, *, collect_tangent=False):
        diagnostic = jnp.full((8,), jnp.nan)
        c = self.config
        if self.method in (ORDINARY, ANNEALED):
            scales = c['anneal_std'] if self.method == ANNEALED else (1.,)
            for i, std in enumerate(scales):
                draw_key = key if i == 0 else jax.random.fold_in(key, i)
                knots, _ = self.sample(mean, draw_key, std)
                cost = mppi_baselines.soft_cost(self.evaluate(state, knots), c)
                mean = mppi_baselines.mppi_update(knots, cost, c['classic_temperature'])
        else:
            knots, noise = self.sample(mean, key, 1.)
            evaluation = self.evaluate(state, knots)
            noise = noise.reshape(self.budget, -1)
            if self.method == STATIC:
                offset = mppi_baselines.static_ppo(noise, mppi_baselines.soft_cost(evaluation, c), c)
            else:
                offset, diagnostic = optimize(noise, normalized_ledgers(evaluation, c), c, self.method == SWITCHING,
                                              collect_tangent)
            mean = jnp.clip(mean + self.sigma * offset.reshape(mean.shape), self.low, self.high)
        controls = self.spline.decode(mean)
        return controls[0], jnp.clip(self.spline.shift(controls), self.low, self.high), diagnostic
