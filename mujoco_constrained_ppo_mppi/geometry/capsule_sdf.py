"""胶囊与凸障碍的平移有符号距离，支持 JAX 广播维度。"""
import jax
import jax.numpy as jnp


def dot(a, b):
    return jnp.sum(a * b, axis=-1)


def norm(a):
    return jnp.linalg.norm(a, axis=-1)


def bisect(lo, hi, slope):
    """定长二分搜索单调导数的零点，并允许端点取最优。"""
    def update(_, bounds):
        low, high = bounds
        mid = (low + high) / 2
        positive = slope(mid) >= 0
        return jnp.where(positive, low, mid), jnp.where(positive, mid, high)

    low, high = jax.lax.fori_loop(0, 24, update, (lo, hi))
    return (low + high) / 2


def capsule_sphere(a, b, radius, center, sphere_radius):
    d = b - a
    t = jnp.clip(dot(center - a, d) / jnp.maximum(dot(d, d), 1e-20), 0, 1)
    return norm(a + t[..., None] * d - center) - radius - sphere_radius


def capsule_box(a, b, radius, half_size):
    """盒自身坐标。分离时投影，内部用盒与线段 Minkowski 和的面法线。"""
    d = b - a
    # 平方距离是分段二次函数。求出每个活动区间内的精确极值点。
    safe_d = jnp.where(jnp.abs(d) > 1e-12, d, 1e-12)
    cuts = jnp.clip(jnp.concatenate(((-half_size - a) / safe_d, (half_size - a) / safe_d), -1), 0, 1)
    bounds = jnp.concatenate((jnp.zeros_like(cuts[..., :1]), jnp.sort(cuts), jnp.ones_like(cuts[..., :1])), -1)
    lo, hi = bounds[..., :-1], bounds[..., 1:]
    x = a[..., None, :] + ((lo + hi) * 0.5)[..., None] * d[..., None, :]
    active_d = jnp.where(jnp.abs(x) > half_size[..., None, :], d[..., None, :], 0)
    residual = a[..., None, :] - jnp.where(x < 0, -half_size[..., None, :], half_size[..., None, :])
    stationary = -dot(active_d, residual) / jnp.maximum(dot(active_d, active_d), 1e-20)
    t = jnp.clip(stationary, lo, hi)
    closest = a[..., None, :] + t[..., None] * d[..., None, :]
    outside = jnp.min(norm(jnp.maximum(jnp.abs(closest) - half_size[..., None, :], 0)), axis=-1)

    midpoint = (a + b) / 2
    axes = jnp.eye(3, dtype=a.dtype)
    crossed = jnp.cross(d[..., None, :], axes)
    length = norm(crossed)
    axes_edge = crossed / jnp.maximum(length[..., None], 1e-12)
    face = half_size + jnp.abs(d) / 2 - jnp.abs(midpoint)
    edge = dot(jnp.abs(axes_edge), half_size[..., None, :]) - jnp.abs(dot(axes_edge, midpoint[..., None, :]))
    depth = jnp.minimum(jnp.min(face, axis=-1), jnp.min(jnp.where(length > 1e-12, edge, jnp.inf), axis=-1))
    return jnp.where(depth >= 0, -depth, outside) - radius


def capsule_cylinder(a, b, radius, cylinder_radius, half_height):
    """有限平盖圆柱自身坐标。投影与支撑函数的标量根求至浮点精度。"""
    d = b - a
    zeros = jnp.zeros_like(a[..., 0])
    ones = jnp.ones_like(zeros)

    def residual(t):
        x = a + t[..., None] * d
        radial = norm(x[..., :2])
        xy = x[..., :2] * jnp.maximum(1 - cylinder_radius / jnp.maximum(radial, 1e-20), 0)[..., None]
        z = x[..., 2] - jnp.clip(x[..., 2], -half_height, half_height)
        return jnp.concatenate((xy, z[..., None]), -1)

    outside = norm(residual(bisect(zeros, ones, lambda t: dot(residual(t), d))))
    midpoint = (a + b) / 2
    v = d / 2
    planar_length = norm(v[..., :2])
    length = norm(v)
    axis_x = v[..., :2] / jnp.maximum(planar_length[..., None], 1e-20)
    axis_x = jnp.where((planar_length > 1e-12)[..., None], axis_x, jnp.array([1., 0.]))
    axis_y = jnp.stack((-axis_x[..., 1], axis_x[..., 0]), -1)
    x = dot(midpoint[..., :2], axis_x)
    y = jnp.abs(dot(midpoint[..., :2], axis_y))
    z = midpoint[..., 2]

    # 圆柱 ⊕ 线段的支撑余量在内部的最小值位于两条分界大圆之一。
    equator = cylinder_radius - jnp.hypot(jnp.maximum(jnp.abs(x) - planar_length, 0), y)
    k = jnp.clip(planar_length / jnp.maximum(length, 1e-20), 0, 1)
    projection = jnp.abs(z * k - x * v[..., 2] / jnp.maximum(length, 1e-20))
    linear = half_height * k - projection
    # 这里二阶导最多换号一次。对凸区间求根，再比较两个端点。
    ratio = (y / jnp.maximum(cylinder_radius * k**2, 1e-20)) ** (2 / 3)
    inflection = jnp.sqrt(jnp.clip((1 - ratio) / jnp.maximum(1 - ratio * k**2, 1e-12), 0, 1))

    def slope(t):
        return (linear + y * t / jnp.sqrt(jnp.maximum(1 - t**2, 1e-16))
                - cylinder_radius * k**2 * t / jnp.sqrt(jnp.maximum(1 - (k * t)**2, 1e-16)))

    t = bisect(inflection, ones, slope)
    arc = cylinder_radius * jnp.sqrt(jnp.maximum(1 - (k * t)**2, 0)) + linear * t - y * jnp.sqrt(jnp.maximum(1 - t**2, 0))
    ends = jnp.minimum(cylinder_radius - y, cylinder_radius * jnp.sqrt(jnp.maximum(1 - k**2, 0)) + linear)
    pole = half_height + jnp.abs(v[..., 2]) - jnp.abs(z)
    depth = jnp.minimum(jnp.minimum(equator, pole), jnp.minimum(arc, ends))
    return jnp.where(depth >= 0, -depth, outside) - radius


def capsule_plane(a, b, radius, normal, offset):
    return jnp.minimum(dot(a, normal), dot(b, normal)) - offset - radius


def capsule_capsule(a, b, radius_a, c, d, radius_b):
    """两个线段的内部临界点与四条边界，共同覆盖退化和平行情况。"""
    u, v, w = b - a, d - c, a - c
    uu, vv, uv = dot(u, u), dot(v, v), dot(u, v)
    uw, vw = dot(u, w), dot(v, w)
    determinant = uu * vv - uv**2
    denominator = jnp.maximum(determinant, 1e-20)
    s, t = (uv * vw - vv * uw) / denominator, (uu * vw - uv * uw) / denominator
    internal = jnp.where((determinant > 1e-16) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1),
                         norm(w + s[..., None] * u - t[..., None] * v) - radius_a - radius_b, jnp.inf)
    return jnp.min(jnp.stack((internal, capsule_sphere(a, b, radius_a, c, radius_b),
                             capsule_sphere(a, b, radius_a, d, radius_b),
                             capsule_sphere(c, d, radius_b, a, radius_a),
                             capsule_sphere(c, d, radius_b, b, radius_a))), axis=0)
