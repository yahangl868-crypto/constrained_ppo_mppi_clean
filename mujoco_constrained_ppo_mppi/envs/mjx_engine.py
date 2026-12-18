"""基于官方整机惯量的 MJX 批量状态预测。"""
import jax
import jax.numpy as jnp
from mujoco import mjx


def mjx_rollout(model, data, substeps):
    mjx_model = mjx.put_model(model, impl='jax')
    mjx_data = mjx.put_data(model, data, impl='jax')

    def predict(q, v, commands):
        data = mjx_data.replace(qpos=q, qvel=v)

        def control_step(data, action):
            data = data.replace(ctrl=action)

            def physics_step(data, _):
                data = mjx.step(mjx_model, data)
                return data, (data.qpos, data.qvel)

            return jax.lax.scan(physics_step, data, None, length=substeps)

        return jax.lax.scan(control_step, data, commands)[1]

    return jax.vmap(predict, in_axes=(None, None, 0))
