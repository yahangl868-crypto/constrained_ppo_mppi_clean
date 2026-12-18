#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
select_python() {
    for executable in python3.11 python3.12; do
        if command -v "$executable" >/dev/null; then
            printf '%s\n' "$executable"
            return
        fi
    done
    echo '根目录的冻结依赖需要 Python 3.11 或 3.12。' >&2
    return 1
}
if [[ ! -x .venv_mujoco/bin/python ]]; then
    "$(select_python)" -m venv .venv_mujoco
fi
unset PYTHONPATH
python_env="$root/.venv_mujoco/bin/python"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
"$python_env" -m pip install --no-cache-dir -U pip wheel setuptools
"$python_env" -m pip install --no-cache-dir -r requirements.txt
cuda_major="$(nvidia-smi | sed -nE 's/.*CUDA Version: ([0-9]+)\..*/\1/p')"
verify_cuda() {
    "$python_env" -c 'import jax; d = jax.devices(); print(jax.__version__, d); assert d and all("CudaDevice" in repr(x) for x in d)'
}
install_jax() {
    "$python_env" -m pip install --no-cache-dir -U "jax[$1]" -c requirements.txt
}
if [[ "$cuda_major" =~ ^[0-9]+$ ]] && (( cuda_major >= 13 )); then
    if ! install_jax cuda13 || ! verify_cuda; then
        "$python_env" -m pip uninstall -y jax-cuda13-plugin jax-cuda13-pjrt
        install_jax cuda12
        verify_cuda
    fi
elif [[ "$cuda_major" == 12 ]]; then
    install_jax cuda12
    verify_cuda
else
    echo '未检测到驱动报告的 CUDA 12 或以上。' >&2
    exit 1
fi
"$python_env" -m pip install --no-cache-dir -U mujoco mujoco-mjx optax pyyaml imageio imageio-ffmpeg -c requirements.txt
verify_cuda
"$python_env" -m pip check
