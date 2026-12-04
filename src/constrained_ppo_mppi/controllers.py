"""六种冻结控制器共享同一个滚动时域入口。"""
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter_ns

import numpy as np

from .costs_and_ledgers import Optimization, baseline_batch, dynamic_batch
from .dynamics import advance, clip_action, first_contact, relative_clearance
from .numba_backend import apply_offset, filter_action, mppi_mean, optimize_compiled, rollouts, sample_actions, static_ppo
from .scenarios import obstacle_centers

PLAIN = "普通 MPPI"
ANNEALED = "三轮退火 MPPI"
STATIC = "原静态加权单轮约束 PPO-MPPI"
BARRIER = "MPPI + 单步 CBF"
PRIMAL_DUAL = "内循环原始-对偶增广拉格朗日约束 PPO-MPPI"
SWITCHING = "安全优先切换式约束 PPO-MPPI"
DYNAMIC = (PRIMAL_DUAL, SWITCHING)
METHODS = (PLAIN, ANNEALED, STATIC, BARRIER, *DYNAMIC)


@dataclass(frozen=True)
class Baseline:
    covariance: tuple[float, ...]
    obstacle_weight: float
    collision_penalty: float
    ppo_steps: int = 0
    cbf_gamma: float | None = None


@dataclass(frozen=True)
class Method:
    name: str
    correlation: float
    candidates: int
    optimization: Optimization | None = None
    baseline: Baseline | None = None
    cbf_grid: tuple[int, int] = (81, 21)


def method_for(name, correlation, budget, settings):
    if name in DYNAMIC:
        return Method(name, correlation, budget, Optimization(**settings["method_optimizations"][name]))
    return Method(name, correlation, budget, baseline=Baseline(**settings["baselines"][name]),
                  cbf_grid=tuple(settings["cbf_grid"]))


STEP_FIELDS = (
    "time_ms", "x", "y", "heading", "speed", "omega", "acceleration", "clearance_m", "obstacle_index",
    "goal_distance_m", "risk_initial", "risk_final", "lambda_final", "lambda_max",
    "safety_steps", "raw_rollout_collision_fraction", "start_clearance_m", "cbf_intervention",
    "cbf_residual", "simulation_time_s",
)
FIELD = {name: index for index, name in enumerate(STEP_FIELDS)}


@lru_cache
def time_weights(gamma, horizon):
    weights = gamma ** np.arange(horizon)
    return weights / weights.sum()


def draws(seed, step, outer, count, center, std, limits, correlation):
    streams = np.random.SeedSequence([seed, step, outer]).spawn(2)
    return sample_actions(np.random.default_rng(streams[0]), np.random.default_rng(streams[1]),
                          count, center, std, limits, correlation)


def plan_dynamic(state, center, scene, method, seed, step, limits, std, centers, *, screened=True):
    config = scene.config
    goal_weights = (config.safety_margin, config.goal_track_weight, config.terminal_goal_weight, config.control_weight)
    opt = method.optimization
    noise, actions = draws(seed, step, 1, method.candidates, center, std, limits, method.correlation)
    states = rollouts(state, actions, config.dt, config.speed_limit)
    task, risk, safety, collisions = dynamic_batch(states, actions, centers, scene.radii, scene.goal,
                                                   *goal_weights, time_weights(opt.gamma, config.horizon),
                                                   opt.critical_clearance, screened)
    step_size = opt.dual_step
    if opt.dual_clearance_scale:
        displacement = state[:2] - centers[0]
        distance = max(0., (np.hypot(displacement[:, 0], displacement[:, 1]) - scene.radii).min())
        step_size /= 1. + (distance / opt.dual_clearance_scale)**4
    parameters = (opt.learning_rate, opt.safety_temperature, opt.risk_limit, opt.penalty,
                  step_size, opt.dual_cap, opt.clip, opt.task_temperature)
    offset, diagnostic, _ = optimize_compiled()(method.name == SWITCHING, noise.reshape(len(noise), -1),
                                                 task, risk, safety, opt.steps, parameters, False)
    center = apply_offset(center, std, offset, limits, method.correlation)
    return center, (*diagnostic, collisions.mean())


def plan_baseline(state, center, scene, method, seed, step, limits, std, centers, *, screened=True):
    config, baseline = scene.config, method.baseline
    goal_weights = (config.safety_margin, config.goal_track_weight, config.terminal_goal_weight, config.control_weight)
    for outer, multiplier in enumerate(baseline.covariance, 1):
        round_std = std * np.sqrt(multiplier)
        noise, actions = draws(seed, step, outer, method.candidates, center, round_std, limits, method.correlation)
        states = rollouts(state, actions, config.dt, config.speed_limit)
        weights = baseline_batch(states, actions, centers, scene.radii, scene.goal, *goal_weights,
                                 baseline.obstacle_weight, baseline.collision_penalty, config.tau, screened)
        if baseline.ppo_steps:
            offset = static_ppo(noise, weights, baseline.ppo_steps, config.ppo_lr, config.clip_eps)
            center = apply_offset(center, round_std, offset, limits, method.correlation)
        else:
            center = clip_action(mppi_mean(center, actions, weights), limits)
    return center, (np.nan,) * 6


def run_episode(scene, method, seed, *, screened=True):
    config = scene.config
    state = np.append(scene.initial, config.v)
    limits = np.asarray(config.action_limits)
    std = np.asarray(config.initial_std)
    center = np.zeros((config.horizon, 2))
    prediction_times = np.arange(config.horizon + 1)
    planner = plan_dynamic if method.optimization else plan_baseline
    barrier = method.name == BARRIER
    if barrier:
        moving = bool(scene.velocities.any())
        barrier_radii = (scene.radii + config.safety_margin)**2
        omega_grid = np.linspace(-limits[0], limits[0], method.cbf_grid[0])
        accel_grid = np.linspace(-limits[1], limits[1], method.cbf_grid[1])
    trace = []
    outcome = "超时"
    for step in range(config.max_iterations):
        start_ns = perf_counter_ns()
        centers = obstacle_centers(scene, (step + prediction_times) * config.dt)
        center, diagnostics = planner(state, center, scene, method, seed, step, limits, std, centers, screened=screened)
        action = center[0].copy()
        changed, residual = False, 0.
        if barrier:
            barrier_centers = np.stack((centers[0], centers[0] + config.dt * scene.velocities))
            action, residual, changed = filter_action(
                state, action, config.dt, config.speed_limit, barrier_centers, barrier_radii,
                method.baseline.cbf_gamma, limits, omega_grid, accel_grid, moving)
        center[:-1] = center[1:]
        center[-1] = 0.
        time_ms = (perf_counter_ns() - start_ns) / 1.e6
        proposed = advance(state, action, config.dt, config.speed_limit)
        start_relative, end_relative = state[:2] - centers[0], proposed[:2] - centers[1]
        clearances = relative_clearance(start_relative, end_relative, scene.radii)
        nearest = clearances.argmin()
        near = (np.hypot(start_relative[:, 0], start_relative[:, 1]) - scene.radii).min()
        fraction = 1.
        if clearances[nearest] < 0.:
            fraction = first_contact(start_relative, end_relative, scene.radii)
            assert 0. <= fraction <= 1.
            outcome = "碰撞"
        state = state + fraction * (proposed - state)
        distance = np.linalg.norm(state[:2] - scene.goal)
        trace.append((time_ms, *state, *action, clearances[nearest], nearest, distance, *diagnostics, near,
                      int(changed), residual, (step + fraction) * config.dt))
        if outcome == "碰撞":
            break
        if distance < config.goal_tolerance:
            outcome = "成功"
            break
    return outcome, np.asarray(trace)
