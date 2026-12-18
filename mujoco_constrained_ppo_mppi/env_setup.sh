#!/usr/bin/env bash
# Run with source from any directory.
_mppi_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f "$_mppi_root/.venv_mujoco/bin/activate" ]]; then
    echo '请先创建 .venv_mujoco。' >&2
    return 1
fi
source "$_mppi_root/.venv_mujoco/bin/activate"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$_mppi_root"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}"
_mppi_gl_selected=''
for _mppi_gl in egl osmesa; do
    if MUJOCO_GL="$_mppi_gl" python -c 'import mujoco; c = mujoco.GLContext(16, 16); c.make_current(); c.free()' >/dev/null 2>&1; then
        _mppi_gl_selected="$_mppi_gl"
        break
    fi
done
if [[ -z $_mppi_gl_selected ]]; then
    echo 'EGL 和 OSMesa 离屏上下文初始化均失败。' >&2
    unset _mppi_root _mppi_gl _mppi_gl_selected
    return 1
fi
export MUJOCO_GL="$_mppi_gl_selected"
unset _mppi_root _mppi_gl _mppi_gl_selected
