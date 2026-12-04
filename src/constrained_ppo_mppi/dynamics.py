"""动作分量为角速度与纵向加速度，状态分量为 x、y、航向与速度。"""
import numpy as np


def clip_action(action, limits):
    return np.clip(action, -limits, limits)


def advance(state, action, dt, speed_limit):
    """与冻结评测相同的半隐式单步，先更新速度与航向，再更新位置。"""
    speed = np.clip(state[3] + action[1] * dt, 0., speed_limit)
    heading = state[2] + action[0] * dt
    x = state[0] + speed * np.cos(heading) * dt
    y = state[1] + speed * np.sin(heading) * dt
    return np.stack((x, y, heading, speed))


def closest_fraction(x, y, dx, dy):
    denominator = dx * dx + dy * dy
    numerator = -(x * dx + y * dy)
    return np.clip(np.divide(numerator, denominator, out=np.zeros_like(x), where=denominator > 0), 0., 1.)


def relative_clearance(start, end, radii):
    x, y = start[..., 0], start[..., 1]
    dx, dy = end[..., 0] - x, end[..., 1] - y
    t = closest_fraction(x, y, dx, dy)
    return np.hypot(x + t * dx, y + t * dy) - radii


def first_contact(start, end, radii):
    """First entrance on the actual relative-motion segment, including moving circles."""
    displacement = end - start
    a = (displacement**2).sum(axis=-1)
    b = (start * displacement).sum(axis=-1)
    c = (start**2).sum(axis=-1) - radii**2
    root = np.sqrt(np.maximum(0., b*b - a*c))
    valid = (a > 0.) & (b*b > a*c) & (relative_clearance(start, end, radii) < 0.)
    fractions = np.divide(-b - root, a, out=np.full_like(a, np.inf), where=valid)
    return float(np.maximum(0., np.where(c <= 0., 0., fractions).min()))
