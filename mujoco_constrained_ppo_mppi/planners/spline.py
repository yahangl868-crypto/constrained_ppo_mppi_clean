"""均匀夹紧 B 样条与滚动时域移位。"""
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline


class Spline:
    def __init__(self, horizon, knots):
        if not 2 <= knots <= horizon:
            raise ValueError('样条控制点数量必须位于 2 与预测步数之间。')
        degree = min(3, knots - 1)
        t = np.r_[np.zeros(degree), np.linspace(0., 1., knots - degree + 1), np.ones(degree)]
        matrix = BSpline.design_matrix(np.linspace(0., 1., horizon), t, degree).toarray()
        self.knots = knots
        self.matrix = jnp.asarray(matrix, dtype=jnp.float32)
        self.inverse = jnp.asarray(np.linalg.pinv(matrix), dtype=jnp.float32)

    def decode(self, knots):
        return self.matrix @ knots

    def shift(self, actions):
        return self.inverse @ jnp.concatenate((actions[1:], actions[-1:]))
