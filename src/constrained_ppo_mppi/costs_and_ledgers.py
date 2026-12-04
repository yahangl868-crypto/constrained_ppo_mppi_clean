"""任务账、安全账、紧迫风险账与固定批次代理目标。"""
from dataclasses import dataclass
import math

import numpy as np
from numba import njit

from .numba_backend import aabb, clearance_kernel


@njit(cache=True)
def objective_cost(states, actions, goal, goal_track, terminal_goal, control_weight):
    samples, horizon, _ = actions.shape
    task = np.empty(samples)
    for i in range(samples):
        distance, effort, change = 0., 0., 0.
        for h in range(horizon):
            dx, dy = states[i, h, 0] - goal[0], states[i, h, 1] - goal[1]
            distance += math.sqrt(dx*dx + dy*dy)
            u, a = actions[i, h, 0], actions[i, h, 1]
            effort += u*u
            effort += a*a
            if h:
                du, da = u - actions[i, h - 1, 0], a - actions[i, h - 1, 1]
                change += du*du
                change += da*da
        dx, dy = states[i, horizon, 0] - goal[0], states[i, horizon, 1] - goal[1]
        task[i] = goal_track * distance + terminal_goal * math.sqrt(dx*dx + dy*dy)
        task[i] += control_weight * effort
        task[i] += 0.5 * control_weight * change
    return task


@njit(cache=True)
def risk_costs(clearance, decay, critical, margin):
    n, horizon = clearance.shape
    risk, safety = np.empty(n), np.empty(n)
    collision = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        risk_sum, buffer_sum, worst, penetration = 0., 0., 0., 0.
        first = horizon
        for h in range(horizon):
            distance = clearance[i, h]
            contact = distance < 0.
            buffer = max(0., margin - distance)
            risk_sum += decay[h] * (max(0., critical - distance) + int(contact))
            buffer_sum += decay[h] * buffer
            worst = max(worst, buffer)
            penetration = max(penetration, -distance)
            if contact and first == horizon:
                first = h
        collision[i] = first < horizon
        risk[i] = risk_sum
        safety[i] = buffer_sum + 0.5 * worst + 2. * penetration
        if collision[i]:
            safety[i] += 2. - first / horizon
    return risk, safety, collision


@njit(cache=True)
def dynamic_batch(states, actions, centers, radii, goal, margin, goal_track, terminal_goal, control_weight,
                  decay, critical, screened):
    geometry = aabb(states, centers, radii, margin, True, screened)
    clearance = clearance_kernel(states, centers, radii, margin, *geometry)
    task = objective_cost(states, actions, goal, goal_track, terminal_goal, control_weight)
    risk, safety, collision = risk_costs(clearance, decay, critical, margin)
    return task, risk, safety, collision


@njit(cache=True)
def endpoint_obstacle_cost(states, centers, radii, margin, weight, penalty, overlap, active, starts, stops):
    scores = np.empty(len(states))
    for i in range(len(states)):
        margin_cost, collisions = 0., 0
        for a in range(len(active)):
            j = active[a]
            hit = False
            for h in range(starts[a], stops[a]):
                if overlap[h, j]:
                    dx = states[i, h, 0] - centers[h, j, 0]
                    dy = states[i, h, 1] - centers[h, j, 1]
                    distance = math.sqrt(dx*dx + dy*dy)
                    invasion = max(0., margin - (distance - radii[j]))
                    margin_cost += invasion * invasion
                    hit = hit or distance < radii[j]
            collisions += int(hit)
        scores[i] = weight * margin_cost + penalty * collisions
    return scores


@njit(cache=True)
def baseline_batch(states, actions, centers, radii, goal, margin, goal_track, terminal_goal, control_weight,
                   obstacle_weight, collision_penalty, tau, screened):
    endpoints, _, active, starts, stops = aabb(states, centers, radii, margin, False, screened)
    task = objective_cost(states, actions, goal, goal_track, terminal_goal, control_weight)
    cost = endpoint_obstacle_cost(states, centers, radii, margin, obstacle_weight, collision_penalty,
                                  endpoints, active, starts, stops)
    logits = -task / tau - cost / tau
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


@dataclass(frozen=True)
class Optimization:
    steps: int
    learning_rate: float = 0.02
    safety_temperature: float = 0.15
    risk_limit: float = 0.02
    penalty: float = 5.
    dual_step: float = 2.
    dual_cap: float = 20.
    gamma: float = 0.88
    critical_clearance: float = 0.10
    clip: float = 0.2
    task_temperature: float = 2.5
    dual_clearance_scale: float = 0.


def advantage(cost, temperature):
    weights = np.exp(-(cost - cost.min()) / temperature)
    return len(cost) * weights / weights.sum() - 1.


def likelihood(noise, offset, risk_cost):
    log_ratio = noise @ offset - 0.5 * (offset @ offset)
    # Stabilize the SNIS normalization independently of the PPO surrogate.
    weights = np.exp(log_ratio - log_ratio.max())
    ratio = np.exp(np.clip(log_ratio, -20., 20.))
    return ratio, (weights @ risk_cost) / weights.sum(), np.abs(log_ratio) < 20.


def surrogate(ratio, valid, advantages, clip):
    flat = ((advantages > 0) & (ratio > 1 + clip)) | ((advantages < 0) & (ratio < 1 - clip))
    weighted = ratio * advantages
    value = np.minimum(weighted, np.clip(ratio, 1 - clip, 1 + clip) * advantages).mean()
    return value, np.where(flat | ~valid, 0., weighted) / ratio.size


def candidate_key(risk, objective, limit):
    return (1, objective) if risk <= limit else (0, -risk)


def optimize_batch(switching, noise, task, risk_cost, safety_cost, steps, parameters, capture):
    learning_rate, safety_temperature, risk_limit, penalty, dual_step, dual_cap, clip, task_temperature = parameters
    offset = np.zeros(noise.shape[1])
    first = np.zeros_like(offset)
    second = np.zeros_like(offset)
    task_adv = advantage(task, task_temperature)
    safe_adv = advantage(safety_cost, safety_temperature) if np.any(safety_cost) else np.zeros_like(safety_cost)
    multiplier = 0.
    max_multiplier = 0.
    safety_steps = 0
    ratio, risk, valid = likelihood(noise, offset, risk_cost)
    initial_risk = risk
    best_offset, best_risk = offset, risk
    best_key = (-1, 0.)
    offsets = np.zeros((steps + 1 if capture else 0, offset.size))
    for step in range(1, steps + 1):
        task_value, coefficients = surrogate(ratio, valid, task_adv, clip)
        unsafe = risk > risk_limit
        if switching:
            key = candidate_key(risk, task_value, risk_limit)
            if key > best_key:
                best_key, best_offset, best_risk = key, offset, risk
            if unsafe:
                safety_steps += 1
                _, coefficients = surrogate(ratio, valid, safe_adv, clip)
        else:
            _, safety_gradient = surrogate(ratio, valid, safe_adv, clip)
            coefficients += (multiplier + penalty * max(0., risk - risk_limit)) * safety_gradient
        gradient = coefficients @ noise - coefficients.sum() * offset
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient**2
        offset = offset + learning_rate * (first / (1. - 0.9**step)) / (
            np.sqrt(second / (1. - 0.999**step)) + 1e-8)
        ratio, risk, valid = likelihood(noise, offset, risk_cost)
        if capture:
            offsets[step] = offset
        if not switching:
            multiplier = min(dual_cap, max(0., multiplier + dual_step * (risk - risk_limit)))
            max_multiplier = max(multiplier, max_multiplier)
    if switching:
        task_value, _ = surrogate(ratio, valid, task_adv, clip)
        if candidate_key(risk, task_value, risk_limit) <= best_key:
            offset, risk = best_offset, best_risk
    return offset, (initial_risk, risk, multiplier, max_multiplier, safety_steps), offsets
