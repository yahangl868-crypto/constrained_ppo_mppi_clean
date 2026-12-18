"""固定候选的任务、安全、时间衰减紧迫风险及剪切代理目标。"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


class Ledger(NamedTuple):
    task: jax.Array
    safety: jax.Array
    risk: jax.Array


def ledgers(evaluation, config):
    clearance = evaluation.clearance
    horizon = clearance.shape[-1]
    time_weights = config['risk_decay'] ** jnp.arange(horizon)
    time_weights /= time_weights.sum()
    contact = clearance <= 0
    invasion = jnp.maximum(config['margin'] - clearance, 0.)
    first = jnp.argmax(contact, axis=-1)
    safety_cost = invasion @ time_weights + 0.5 * invasion.max(axis=-1)
    safety_cost += 2 * jnp.maximum(0, -clearance.min(axis=-1))
    safety_cost += jnp.any(contact, axis=-1) * (2 - first / horizon)
    risk = (jnp.maximum(config['critical_clearance'] - clearance, 0.) + contact) @ time_weights
    return Ledger(advantage(evaluation.task, config['task_temperature']),
                  advantage(safety_cost, config['safety_temperature']), risk)


def advantage(cost, temperature):
    return cost.size * jax.nn.softmax(-cost / temperature) - 1


def likelihood(noise, offset, risk_cost):
    log_ratio = noise @ offset - 0.5 * (offset @ offset)
    ratio = jnp.exp(jnp.clip(log_ratio, -20., 20.))
    return ratio, jax.nn.softmax(log_ratio) @ risk_cost, jnp.abs(log_ratio) < 20.


def surrogate(noise, offset, ratio, valid, advantages, clip):
    weighted = ratio * advantages
    clipped = jnp.clip(ratio, 1 - clip, 1 + clip) * advantages
    gradient_weights = jnp.where(valid & (weighted <= clipped), weighted, 0.) / ratio.size
    gradient = gradient_weights @ noise - gradient_weights.sum() * offset
    return jnp.minimum(weighted, clipped).mean(), gradient


def adam(gradient, offset, first, second, step, rate):
    first = 0.9 * first + 0.1 * gradient
    second = 0.999 * second + 0.001 * gradient**2
    offset = offset + rate * (first / (1 - 0.9**step)) / (jnp.sqrt(second / (1 - 0.999**step)) + 1e-8)
    return offset, first, second
