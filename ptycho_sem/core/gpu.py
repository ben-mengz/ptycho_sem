"""Optional CUDA (CuPy) acceleration for Timepix hit binning.

Everything here is optional: ``get_cupy()`` returns None when CuPy, the GPU
or NVRTC is unavailable, or when PTYCHO_SEM_GPU=0, and the callers then use
their CPU (NumPy/Numba) path. Environment knobs:

    PTYCHO_SEM_GPU=0                    disable the GPU path
    PTYCHO_SEM_GPU_VRAM_FRACTION=0.5    share of the currently free VRAM the
                                        4D-STEM cube may use (rest is left for
                                        Nion Swift, pypty, rbf, ...)
"""

import logging
import os
import sys
import threading

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_cupy = None
_checked = False
_kernels = {}


def add_cuda_wheel_dlls():
    """CuPy 13.x does not search the CUDA 13 pip wheels' DLL folder
    (site-packages/nvidia/cu13/bin/x86_64), so NVRTC - needed for every
    custom kernel - fails to load. Put that folder on the DLL search path
    (and PATH, which nvrtc uses to find nvrtc-builtins)."""
    if os.name != "nt":
        return
    folder = os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "cu13", "bin", "x86_64")
    if not os.path.isdir(folder):
        return
    path = os.environ.get("PATH", "")
    if folder.lower() not in path.lower():
        os.environ["PATH"] = folder + os.pathsep + path
    try:
        os.add_dll_directory(folder)
    except (OSError, AttributeError):
        pass


def get_cupy():
    """The cupy module if a working CUDA GPU is available, else None."""
    global _cupy, _checked
    if _checked:
        return _cupy
    with _lock:
        if _checked:
            return _cupy
        if os.getenv("PTYCHO_SEM_GPU", "1").strip().lower() in ("0", "false", "no", "off"):
            logger.info("GPU hit binning disabled (PTYCHO_SEM_GPU=0).")
        else:
            try:
                add_cuda_wheel_dlls()
                import cupy as cp
                # Compile and run a tiny kernel: proves NVRTC and the driver work.
                probe = cp.RawKernel(
                    r'extern "C" __global__ void probe(unsigned int* o) { atomicAdd(o, 1u); }', "probe")
                out = cp.zeros(1, dtype=cp.uint32)
                probe((1,), (32,), (out,))
                if int(out[0]) != 32:
                    raise RuntimeError("probe kernel returned a wrong result")
                _cupy = cp
                name = cp.cuda.runtime.getDeviceProperties(0)["name"]
                name = name.decode() if isinstance(name, bytes) else name
                logger.info("GPU hit binning enabled on %s.", name)
            except Exception as e:
                logger.warning("GPU hit binning unavailable, using the CPU: %s", e)
                _cupy = None
        _checked = True
        return _cupy


def free_vram_bytes():
    cp = get_cupy()
    if cp is None:
        return 0
    free, _total = cp.cuda.Device().mem_info
    # Memory CuPy's pool holds but is not using is free for us too.
    pool = cp.get_default_memory_pool()
    return int(free + pool.free_bytes())


def vram_budget_bytes():
    try:
        fraction = float(os.getenv("PTYCHO_SEM_GPU_VRAM_FRACTION", "0.5"))
    except ValueError:
        fraction = 0.5
    return int(free_vram_bytes() * min(max(fraction, 0.05), 0.9))


def kernel(name, source):
    """Compile ``source`` once and return its ``name`` kernel."""
    cp = get_cupy()
    key = (name, source)
    k = _kernels.get(key)
    if k is None:
        with _lock:
            k = _kernels.get(key)
            if k is None:
                k = cp.RawKernel(source, name)
                _kernels[key] = k
    return k


# Hits are uploaded as the raw normalized structured array
# [("address", u4), ("tot", u4), ("toa", u8)] - 16 bytes, no field copies.
HIT_STRUCT = r"""
struct Hit { unsigned int address; unsigned int tot; unsigned long long toa; };
"""

# numpy's float floor_divide / remainder (npy_divmod), so the GPU picks
# exactly the same scan pixel as the CPU path at every boundary.
NPY_DIVMOD = r"""
__device__ __forceinline__ double npy_floordiv(double a, double b, double* rem) {
    double mod = fmod(a, b);
    double div = (a - mod) / b;
    if (mod != 0.0 && ((b < 0) != (mod < 0))) { mod += b; div -= 1.0; }
    double floordiv;
    if (div != 0.0) {
        floordiv = floor(div);
        if (div - floordiv > 0.5) floordiv += 1.0;
    } else {
        floordiv = copysign(0.0, a / b);
    }
    *rem = mod;
    return floordiv;
}
"""


def launch_config(n, threads=256):
    blocks = max(1, min((int(n) + threads - 1) // threads, 65535))
    return (blocks,), (threads,)
