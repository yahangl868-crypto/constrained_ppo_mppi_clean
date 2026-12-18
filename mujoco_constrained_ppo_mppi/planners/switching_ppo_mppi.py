"""安全优先切换式约束 PPO-MPPI。"""
from math import isfinite

import jax
import jax.numpy as jnp

from .three_ledger import adam, likelihood, surrogate

TANGENT_EPS = 1e-8


def tangent_weight(config):
    weight = float(config.get('tangent_weight', 0.0))
    if not isfinite(weight) or weight < 0.:
        raise ValueError('tangent_weight 必须是有限非负数。')
    return weight


def tangent_projection(task, safety):
    safety_squared = safety @ safety
    dot = task @ safety
    projected = task - (jnp.minimum(0., dot) / (safety_squared + TANGENT_EPS)) * safety
    return projected, dot, jnp.sqrt(safety_squared), jnp.linalg.norm(projected)


def tangential_ascent(safety, projection, weight):
    projected, _, safety_norm, projected_norm = projection
    scale = weight * safety_norm / (projected_norm + TANGENT_EPS)
    valid = (safety_norm > TANGENT_EPS) & (projected_norm > TANGENT_EPS)
    return jnp.where(valid, safety + scale * projected, safety)


def projection_diagnostic(task, safety, projection, unsafe):
    projected, dot, safety_norm, projected_norm = projection
    task_norm = jnp.linalg.norm(task)

    def cosine(inner, norm):
        return jnp.where((safety_norm > TANGENT_EPS) & (norm > TANGENT_EPS),
                         jnp.clip(inner / jnp.maximum(safety_norm * norm, jnp.finfo(task.dtype).tiny), -1., 1.),
                         jnp.nan)

    return jnp.where(unsafe, jnp.array([dot < 0., cosine(dot, task_norm),
                                      cosine(projected @ safety, projected_norm)]), jnp.nan)


def optimize(noise, ledger, config):
    zero = jnp.zeros(noise.shape[-1], dtype=noise.dtype)
    limit = config['switch_risk_limit']
    weight = tangent_weight(config)
    initial = ledger.risk.mean()

    def select(offset, risk, value, best, best_risk, best_task):
        feasible, best_feasible = risk <= limit, best_risk <= limit
        better = jnp.where(feasible, (~best_feasible | (value > best_task)), (~best_feasible & (risk < best_risk)))
        return jnp.where(better, offset, best), jnp.where(better, risk, best_risk), jnp.where(better, value, best_task)

    def update(i, state):
        offset, first, second, best, best_risk, best_task, switches = state
        ratio, risk, valid = likelihood(noise, offset, ledger.risk)
        value, task = surrogate(noise, offset, ratio, valid, ledger.task, config['clip'])
        _, safety = surrogate(noise, offset, ratio, valid, ledger.safety, config['clip'])
        best, best_risk, best_task = select(offset, risk, value, best, best_risk, best_task)
        safe_step = risk > limit
        safe_direction = tangential_ascent(safety, tangent_projection(task, safety), weight) if weight else safety
        offset, first, second = adam(jnp.where(safe_step, safe_direction, task), offset, first, second, i + 1,
                                     config['switch_rate'])
        switches += safe_step.astype(switches.dtype)
        return offset, first, second, best, best_risk, best_task, switches

    offset, _, _, best, best_risk, best_task, switches = jax.lax.fori_loop(
        0, config['switch_updates'], update, (zero, zero, zero, zero, initial, -jnp.inf, jnp.int32(0)))
    ratio, risk, valid = likelihood(noise, offset, ledger.risk)
    value, _ = surrogate(noise, offset, ratio, valid, ledger.task, config['clip'])
    best, final, _ = select(offset, risk, value, best, best_risk, best_task)
    return best, (initial, final, jnp.nan, jnp.nan, switches)
