"""三种经典共享缓冲平方罚和显式碰撞罚。"""
import jax
import jax.numpy as jnp

from .three_ledger import adam, advantage, surrogate


def soft_cost(evaluation, config):
    clearance = evaluation.clearance
    invasion = jnp.maximum(config['margin'] - clearance, 0.)
    return (evaluation.task + config['buffer_weight'] * jnp.mean(invasion**2, axis=-1)
            + config['collision_weight'] * jnp.any(clearance <= 0, axis=-1))


def mppi_update(knots, cost, temperature):
    return jnp.einsum('n,nkd->kd', jax.nn.softmax(-cost / temperature), knots)


def static_ppo(noise, cost, config):
    """固定静态代价权重，在同一候选上进行剪切更新。"""
    advantages = advantage(cost, config['classic_temperature'])
    zero = jnp.zeros(noise.shape[-1], dtype=noise.dtype)

    def update(i, state):
        offset, first, second = state
        log_ratio = noise @ offset - 0.5 * (offset @ offset)
        ratio = jnp.exp(jnp.clip(log_ratio, -20., 20.))
        _, gradient = surrogate(noise, offset, ratio, jnp.abs(log_ratio) < 20., advantages, config['clip'])
        return adam(gradient, offset, first, second, i + 1, config['static_rate'])

    offset, _, _ = jax.lax.fori_loop(0, config['static_updates'], update, (zero, zero, zero))
    return offset
