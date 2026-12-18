"""在相同预算、动作表示、任务代价与碰撞口径下规划。"""
import jax
import jax.numpy as jnp

from . import mppi_baselines, primal_dual_ppo_mppi, switching_ppo_mppi
from .spline import Spline
from .three_ledger import ledgers

ORDINARY = '普通 MPPI'
ANNEALED = '三轮退火 MPPI'
STATIC = '原静态加权单轮约束 PPO-MPPI'
DUAL = '内循环原始-对偶增广拉格朗日约束 PPO-MPPI'
SWITCHING = '安全优先切换式约束 PPO-MPPI'
METHODS = (ORDINARY, ANNEALED, STATIC, DUAL, SWITCHING)


class Planner:
    def __init__(self, task, config, method):
        self.task, self.config, self.method = task, config, method
        if method not in METHODS:
            raise ValueError(f'未知方法 {method}')
        self.budget = config['budget']
        if self.budget < 3 or self.budget % 3:
            raise ValueError('候选总预算必须是 3 的正倍数。')
        self.spline = Spline(config['horizon'], config['knots'])
        self.low, self.high = jnp.asarray(task.action_low), jnp.asarray(task.action_high)
        self.sigma = jnp.broadcast_to(jnp.array(config['noise_std']), self.low.shape)
        self._optimize = jax.jit(self._plan)

    def initial_mean(self, state):
        return jnp.tile(self.task.nominal_action(state), (self.spline.knots, 1))

    def plan(self, state, mean, key):
        return self._optimize(state, mean, key)

    def _evaluate(self, state, mean, noise, sigma):
        knots = jnp.clip(mean + sigma * noise, self.low, self.high)
        actions = self.spline.decode(knots)
        rollouts = self.task.rollout_batch(state, actions)
        return knots, self.task.evaluate_rollouts(rollouts, actions)

    def _plan(self, state, mean, key):
        mean, scale = self.task.sampling_proposal(state, mean)
        sigma = self.sigma * scale
        noise = jax.random.normal(key, (self.budget, *mean.shape), dtype=mean.dtype)
        diagnostic = (jnp.nan,) * 5
        if self.method in (ANNEALED, ORDINARY):
            groups = 3 if self.method == ANNEALED else 1
            for batch, covariance in zip(jnp.split(noise, groups), (1., 0.5, 0.25)):
                knots, evaluation = self._evaluate(state, mean, batch, sigma * covariance**0.5)
                cost = mppi_baselines.soft_cost(evaluation, self.config)
                mean = mppi_baselines.mppi_update(knots, cost, self.config['classic_temperature'])
        else:
            _, evaluation = self._evaluate(state, mean, noise, sigma)
            flat_noise = noise.reshape(self.budget, -1)
            if self.method == STATIC:
                cost = mppi_baselines.soft_cost(evaluation, self.config)
                offset = mppi_baselines.static_ppo(flat_noise, cost, self.config)
            else:
                ledger = ledgers(evaluation, self.config)
                optimizer = primal_dual_ppo_mppi.optimize if self.method == DUAL else switching_ppo_mppi.optimize
                offset, diagnostic = optimizer(flat_noise, ledger, self.config)
            mean = jnp.clip(mean + sigma * offset.reshape(mean.shape), self.low, self.high)
        actions = self.spline.decode(mean)
        return actions[0], jnp.clip(self.spline.shift(actions), self.low, self.high), jnp.array(diagnostic)
