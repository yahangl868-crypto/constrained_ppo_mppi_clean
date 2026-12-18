"""球与原生 MuJoCo 障碍图元的闭式平移净空，支持 JAX 广播。"""
import jax.numpy as jnp


def norm(vector):
    return jnp.linalg.norm(vector, axis=-1)


def signed_box(center, radius, half_size):
    delta = jnp.abs(center) - half_size
    return norm(jnp.maximum(delta, 0.)) + jnp.minimum(delta.max(axis=-1), 0.) - radius


def signed_cylinder(center, radius, cylinder_radius, half_height):
    radial = norm(center[..., :2]) - cylinder_radius
    vertical = jnp.abs(center[..., 2]) - half_height
    return jnp.hypot(jnp.maximum(radial, 0.), jnp.maximum(vertical, 0.)) + jnp.minimum(jnp.maximum(radial, vertical), 0.) - radius


def signed_sphere(center, radius, other_radius):
    return norm(center) - radius - other_radius


def sphere_box(center, radius, obstacle, half_size, rotation):
    """rotation 把箱体自身坐标映射到世界坐标。"""
    local = jnp.einsum('...i,...ij->...j', center - obstacle, rotation)
    return signed_box(local, radius, half_size)


def sphere_plane(center, radius, normal, offset):
    return jnp.sum(center * normal, axis=-1) - offset - radius
