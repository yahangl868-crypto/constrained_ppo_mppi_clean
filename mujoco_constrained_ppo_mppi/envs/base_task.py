"""控制器与机器人环境的接口。"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import NamedTuple

import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / 'assets'


class Rollouts(NamedTuple):
    qpos: object  # [样本, 控制步, …]
    qvel: object
    site: object
    clearance: object  # [样本, 控制步]，包含控制步内所检查的最小净空


class Evaluation(NamedTuple):
    task: object
    clearance: object


class Transition(NamedTuple):
    state: object
    clearance: float
    contact: bool
    success: bool


class BaseTask(ABC):
    action_low: np.ndarray
    action_high: np.ndarray
    dt: float

    @abstractmethod
    def reset(self, seed):
        """复位物理仿真并返回规划器可传回的状态。"""

    @abstractmethod
    def step_true(self, action) -> Transition:
        """执行一步限幅控制并返回测量数据。"""

    @abstractmethod
    def rollout_batch(self, state, actions) -> Rollouts:
        """从同一状态预测一批动作，保持真实状态不变。"""

    @abstractmethod
    def evaluate_rollouts(self, rollouts, actions) -> Evaluation:
        """从共享预测结果计算任务代价和带符号净空。"""

    @abstractmethod
    def nominal_action(self, state):
        """提供机器人可执行的初始动作。"""

    def sampling_proposal(self, state, mean):
        """提供所有规划方法可共享的控制点先验与噪声比例。"""
        return mean, 1.
