"""内循环原始-对偶增广拉格朗日约束 PPO-MPPI。"""
import jax
import jax.numpy as jnp

from .three_ledger import adam, likelihood, surrogate


def optimize(noise, ledger, config):
    zero = jnp.zeros(noise.shape[-1], dtype=noise.dtype)
    limit = config['dual_risk_limit']
    initial = ledger.risk.mean()

    def update(i, state):
        offset, first, second, multiplier, maximum = state
        ratio, risk, valid = likelihood(noise, offset, ledger.risk)
        _, task = surrogate(noise, offset, ratio, valid, ledger.task, config['clip'])
        _, safety = surrogate(noise, offset, ratio, valid, ledger.safety, config['clip'])
        gradient = task + (multiplier + config['dual_penalty'] * jnp.maximum(risk - limit, 0)) * safety
        offset, first, second = adam(gradient, offset, first, second, i + 1, config['dual_rate'])
        _, next_risk, _ = likelihood(noise, offset, ledger.risk)
        multiplier = jnp.clip(multiplier + config['dual_step'] * (next_risk - limit), 0, config['dual_cap'])
        return offset, first, second, multiplier, jnp.maximum(maximum, multiplier)

    offset, _, _, multiplier, maximum = jax.lax.fori_loop(
        0, config['dual_updates'], update, (zero, zero, zero, jnp.zeros_like(initial), jnp.zeros_like(initial)))
    _, final, _ = likelihood(noise, offset, ledger.risk)
    return offset, (initial, final, multiplier, maximum, jnp.nan)
