"""候选轨迹积分、精确包围盒筛选和单步屏障滤波。"""
from functools import lru_cache
import math

import numpy as np
from numba import njit
from numba.extending import register_jitable


@njit(cache=True)
def rollouts(state, controls, dt, speed_limit):
    count, horizon, _ = controls.shape
    output = np.empty((count, horizon + 1, 4))
    for sample in range(count):
        x, y, heading, speed = state
        output[sample, 0] = state
        for t in range(horizon):
            speed = min(speed_limit, max(0., speed + controls[sample, t, 1] * dt))
            heading += controls[sample, t, 0] * dt
            x += speed * math.cos(heading) * dt
            y += speed * math.sin(heading) * dt
            output[sample, t + 1, 0] = x
            output[sample, t + 1, 1] = y
            output[sample, t + 1, 2] = heading
            output[sample, t + 1, 3] = speed
    return output


@njit(cache=True)
def clearance_kernel(states, centers, radii, margin, endpoints, segments, active, starts, stops):
    count, length, _ = states.shape
    clearance = np.full((count, length - 1), margin)
    for sample in range(count):
        for a in range(len(active)):
            index = active[a]
            radius = radii[index]
            start, stop = starts[a], stops[a]
            x = states[sample, start, 0] - centers[start, index, 0]
            y = states[sample, start, 1] - centers[start, index, 1]
            if start > 0 and endpoints[start, index]:
                clearance[sample, start - 1] = min(clearance[sample, start - 1], math.sqrt(x*x + y*y) - radius)
            for t in range(start + 1, stop):
                xx = states[sample, t, 0] - centers[t, index, 0]
                yy = states[sample, t, 1] - centers[t, index, 1]
                if endpoints[t, index]:
                    distance = math.sqrt(xx*xx + yy*yy) - radius
                    clearance[sample, t - 1] = min(clearance[sample, t - 1], distance)
                if (segments[t - 1, index] and min(x, xx) <= radius and max(x, xx) >= -radius
                        and min(y, yy) <= radius and max(y, yy) >= -radius):
                    dx, dy = xx - x, yy - y
                    scaling = dx*dx + dy*dy
                    alpha = min(1., max(0., -(x*dx + y*dy) / scaling)) if scaling > 0. else 0.
                    swept = math.hypot(x + alpha*dx, y + alpha*dy) - radius
                    if swept < 0.:
                        clearance[sample, t - 1] = min(clearance[sample, t - 1], swept)
                x, y = xx, yy
    return clearance


@njit(cache=True)
def sample_actions(steering_rng, acceleration_rng, count, center, std, limits, correlation):
    horizon = len(center)
    steering = steering_rng.standard_normal((count, horizon))
    acceleration = acceleration_rng.standard_normal((count, horizon))
    noise = np.empty((count, horizon, 2))
    actions = np.empty_like(noise)
    innovation_scale = math.sqrt(1. - correlation * correlation)
    for sample in range(count):
        colored = steering[sample, 0]
        for t in range(horizon):
            noise[sample, t, 0] = steering[sample, t]
            noise[sample, t, 1] = acceleration[sample, t]
            if t > 0:
                colored = correlation * colored + innovation_scale * steering[sample, t]
            actions[sample, t, 0] = min(limits[0], max(-limits[0], center[t, 0] + std[0] * colored))
            actions[sample, t, 1] = min(limits[1], max(-limits[1], center[t, 1] + std[1] * acceleration[sample, t]))
    return noise, actions


@njit(cache=True)
def aabb(states, centers, radii, margin, swept, screened):
    count, length, _ = states.shape
    obstacles = len(radii)
    low_x, high_x = np.full(length, np.inf), np.full(length, -np.inf)
    low_y, high_y = np.full(length, np.inf), np.full(length, -np.inf)
    if screened:
        for sample in range(count):
            for t in range(length):
                x, y = states[sample, t, 0], states[sample, t, 1]
                low_x[t], high_x[t] = min(low_x[t], x), max(high_x[t], x)
                low_y[t], high_y[t] = min(low_y[t], y), max(high_y[t], y)
    endpoints = np.zeros((length, obstacles), dtype=np.bool_)
    segments = np.zeros((length - 1, obstacles), dtype=np.bool_)
    active = np.empty(obstacles, dtype=np.int64)
    starts = np.empty_like(active)
    stops = np.empty_like(active)
    n_active = 0
    for obstacle in range(obstacles):
        radius = radii[obstacle] + 1e-12
        pad = radius + margin
        start, stop = length, 0
        for t in range(length):
            cx, cy = centers[t, obstacle, 0], centers[t, obstacle, 1]
            if not screened or (cx + pad >= low_x[t] and cx - pad <= high_x[t] and
                                cy + pad >= low_y[t] and cy - pad <= high_y[t]):
                endpoints[t, obstacle] = True
                start, stop = min(start, t), t + 1
        if swept:
            for t in range(length - 1):
                cx, cy = centers[t, obstacle, 0], centers[t, obstacle, 1]
                nx, ny = centers[t + 1, obstacle, 0], centers[t + 1, obstacle, 1]
                if not screened or (min(low_x[t] - cx, low_x[t + 1] - nx) <= radius and
                                    max(high_x[t] - cx, high_x[t + 1] - nx) >= -radius and
                                    min(low_y[t] - cy, low_y[t + 1] - ny) <= radius and
                                    max(high_y[t] - cy, high_y[t + 1] - ny) >= -radius):
                    segments[t, obstacle] = True
                    start, stop = min(start, t), max(stop, t + 2)
        if stop > start:
            active[n_active], starts[n_active], stops[n_active] = obstacle, start, stop
            n_active += 1
    return endpoints, segments, active[:n_active], starts[:n_active], stops[:n_active]


@njit(cache=True)
def apply_offset(center, std, offset, limits, correlation):
    result = np.empty_like(center)
    colored = offset[0]
    innovation_scale = math.sqrt(1. - correlation * correlation)
    for h in range(len(center)):
        if h:
            colored = correlation * colored + innovation_scale * offset[h * 2]
        result[h, 0] = min(limits[0], max(-limits[0], center[h, 0] + std[0] * colored))
        result[h, 1] = min(limits[1], max(-limits[1], center[h, 1] + std[1] * offset[h * 2 + 1]))
    return result


@lru_cache(maxsize=1)
def optimize_compiled():
    from .costs_and_ledgers import advantage, candidate_key, likelihood, optimize_batch, surrogate

    for function in (advantage, candidate_key, likelihood, surrogate):
        register_jitable(function)
    return njit(cache=True)(optimize_batch)


@njit(cache=True)
def mppi_mean(center, actions, weights):
    result = np.zeros_like(center)
    for i in range(len(actions)):
        for h in range(len(center)):
            result[h, 0] += weights[i] * (actions[i, h, 0] - center[h, 0])
            result[h, 1] += weights[i] * (actions[i, h, 1] - center[h, 1])
    return center + result


@njit(cache=True)
def static_ppo(noise, weights, steps, rate, clip):
    count = len(noise)
    eps = noise.reshape(count, -1)
    offset = np.zeros(eps.shape[1])
    mean = np.zeros_like(offset)
    variance = np.zeros_like(offset)
    advantage = count * weights - 1.
    for step in range(1, steps + 1):
        ratio = np.exp(eps @ offset - 0.5 * (offset @ offset))
        flat = ((advantage > 0.) & (ratio > 1. + clip)) | ((advantage < 0.) & (ratio < 1. - clip))
        active = np.where(flat, 0., ratio * advantage) / count
        gradient = active @ eps - active.sum() * offset
        mean = 0.9 * mean + (1. - 0.9) * gradient
        variance = 0.999 * variance + (1. - 0.999) * gradient**2
        offset += rate * (mean / (1. - 0.9**step)) / (np.sqrt(variance / (1. - 0.999**step)) + 1e-8)
    return offset


@njit(cache=True)
def cbf_residual(state, omega, acceleration, dt, speed_limit, start_centers, end_centers, radii_sq, gamma, moving):
    x, y, heading, speed = state
    speed = min(speed_limit, max(0., speed + acceleration * dt))
    heading += omega * dt
    px, py = x + speed * math.cos(heading) * dt, y + speed * math.sin(heading) * dt
    residual = 0.
    for j in range(len(radii_sq)):
        sx, sy = x - start_centers[j, 0], y - start_centers[j, 1]
        ex, ey = px - end_centers[j, 0], py - end_centers[j, 1]
        dx, dy = (ex - sx, ey - sy) if moving else (px - x, py - y)
        length = dx*dx + dy*dy
        fraction = min(1., max(0., -(sx*dx + sy*dy) / length)) if length > 0. else 0.
        qx, qy = sx + fraction * dx, sy + fraction * dy
        closest = qx*qx + qy*qy
        if moving:
            radius = math.sqrt(radii_sq[j])
            closest = (math.hypot(qx, qy) - radius + radius)**2
        start_h = sx*sx + sy*sy - radii_sq[j]
        end_h = ex*ex + ey*ey - radii_sq[j]
        residual = max(residual, (1. - gamma) * start_h - end_h, min(0., start_h) - (closest - radii_sq[j]))
    return residual


@njit(cache=True)
def filter_action(state, nominal, dt, speed_limit, centers, radii_sq, gamma, limits, omega_grid, accel_grid, moving):
    args = (dt, speed_limit, centers[0], centers[1], radii_sq, gamma, moving)
    tolerance = 1.e-9
    value = cbf_residual(state, nominal[0], nominal[1], *args)
    if value <= tolerance:
        return nominal, 0., False
    best_omega, best_acceleration, best_residual, best_distance = nominal[0], nominal[1], np.inf, np.inf
    for i in range(len(omega_grid) + 1):
        omega = omega_grid[i] if i < len(omega_grid) else nominal[0]
        for j in range(len(accel_grid) + 1):
            accel = accel_grid[j] if j < len(accel_grid) else nominal[1]
            distance = ((omega - nominal[0]) / limits[0])**2 + ((accel - nominal[1]) / limits[1])**2
            if best_residual <= tolerance and distance >= best_distance:
                continue
            residual = cbf_residual(state, omega, accel, *args)
            if (residual <= tolerance or best_residual > tolerance) and (
                    (residual <= tolerance and (best_residual > tolerance or distance < best_distance)) or
                    (best_residual > tolerance and (residual, distance) < (best_residual, best_distance))):
                best_omega, best_acceleration, best_residual, best_distance = omega, accel, residual, distance
    action = np.array([best_omega, best_acceleration])
    changed = best_omega != nominal[0] or best_acceleration != nominal[1]
    return action, best_residual, changed
