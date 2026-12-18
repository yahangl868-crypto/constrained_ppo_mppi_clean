"""无量纲安全分账、白化 SNIS 和 v2 优化器的可核验统计。"""
import jax
import jax.numpy as jnp

from .three_ledger import Ledger, adam, advantage, surrogate
from .switching_ppo_mppi import projection_diagnostic, tangent_projection, tangent_weight, tangential_ascent

RISK_INITIAL, RISK_SELECTED, RISK_LAST, ESS_LAST, SELECTED, SAFETY_UPDATES, TOTAL_UPDATES, CLIP_LAST = range(8)
TANGENT_DIAGNOSTIC_START = 8
CONFLICT, COSINE_BEFORE, COSINE_AFTER = range(3)


def normalized_ledgers(evaluation, config):
    d = evaluation.clearance
    horizon = d.shape[-1]
    time = config['risk_decay'] ** jnp.arange(horizon)
    time /= time.sum()
    impact = d <= 0.
    buffer = jnp.clip(1 - d / config['safety_buffer'], 0., 1.)
    penetration = jnp.maximum(0., -d / config['safety_buffer'])
    early = jnp.any(impact, axis=-1) * (2. - jnp.argmax(impact, axis=-1) / horizon)
    safety = buffer @ time + .5 * buffer.max(axis=-1) + 2 * penetration.max(axis=-1) + early
    radar = (jnp.maximum(0., 1 - d / config['critical_clearance']) + impact) @ time
    return Ledger(advantage(evaluation.task, config['task_temperature']),
                  advantage(safety, config['safety_temperature']), radar)


def likelihood(noise, shift, radar):
    logs = noise @ shift - .5 * (shift @ shift)
    ratio = jnp.exp(jnp.clip(logs, -20., 20.))
    weights = jax.nn.softmax(logs)
    return ratio, weights @ radar, jnp.abs(logs) < 20., 100 / (weights.size * jnp.sum(weights**2))


def optimize(noise, ledger, config, switching, collect_tangent=False):
    limit = config['switch_risk_limit'] if switching else config['dual_risk_limit']
    steps = config['switch_updates'] if switching else config['dual_updates']
    rate = config['switch_rate'] if switching else config['dual_rate']
    clip = config['clip']
    zero = jnp.zeros(noise.shape[-1], dtype=noise.dtype)
    initial = ledger.risk.mean()
    weight = tangent_weight(config) if switching else 0.
    collect = switching and collect_tangent

    def select(offset, risk, objective, i, incumbent):
        best, best_risk, best_task, index = incumbent
        feasible, best_feasible = risk <= limit, best_risk <= limit
        replace = jnp.where(feasible, (~best_feasible | (objective > best_task)), (~best_feasible & (risk < best_risk)))
        return tuple(jnp.where(replace, x, y) for x, y in zip((offset, risk, objective, i), incumbent))

    def update(i, state):
        offset, m, v, multiplier, safe_steps, best = state[:6]
        ratio, risk, valid, _ = likelihood(noise, offset, ledger.risk)
        objective, task = surrogate(noise, offset, ratio, valid, ledger.task, clip)
        _, safety = surrogate(noise, offset, ratio, valid, ledger.safety, clip)
        unsafe = risk > limit
        if switching:
            best = select(offset, risk, objective, i, best)
            if weight or collect:
                projection = tangent_projection(task, safety)
            safe_direction = tangential_ascent(safety, projection, weight) if weight else safety
            direction = jnp.where(unsafe, safe_direction, task)
        else:
            direction = task + (multiplier + config['dual_penalty'] * jnp.maximum(risk - limit, 0.)) * safety
        offset, m, v = adam(direction, offset, m, v, i + 1, rate)
        if not switching:
            _, new_risk, _, _ = likelihood(noise, offset, ledger.risk)
            multiplier = jnp.clip(multiplier + config['dual_step'] * (new_risk - limit), 0., config['dual_cap'])
        updated = (offset, m, v, multiplier, safe_steps + unsafe.astype(jnp.int32), best)
        if collect:
            return (*updated, state[6].at[i].set(projection_diagnostic(task, safety, projection, unsafe)))
        return updated

    state = (zero, zero, zero, jnp.zeros_like(initial), jnp.int32(0), (zero, initial, -jnp.inf, jnp.int32(0)))
    if collect:
        state = (*state, jnp.full((steps, 3), jnp.nan, dtype=noise.dtype))
    result = jax.lax.fori_loop(0, steps, update, state)
    offset, _, _, _, safe_steps, best = result[:6]
    ratio, final_risk, valid, ess = likelihood(noise, offset, ledger.risk)
    clipped = 100 * jnp.mean((ratio < 1 - clip) | (ratio > 1 + clip))
    if switching:
        value, _ = surrogate(noise, offset, ratio, valid, ledger.task, clip)
        offset, selected_risk, _, index = select(offset, final_risk, value, jnp.int32(steps), best)
    else:
        selected_risk, index = final_risk, jnp.int32(steps)
    diagnostic = jnp.array([initial, selected_risk, final_risk, ess, index, safe_steps, steps, clipped])
    if collect:
        diagnostic = jnp.concatenate((diagnostic, result[6].ravel()))
    return offset, diagnostic
