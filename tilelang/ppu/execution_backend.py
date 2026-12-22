from __future__ import annotations

from functools import wraps
from threading import Lock

from tvm.tirx import PrimFunc

from tilelang.backend.execution_backend import ExecutionBackendSpec, KernelCallable


def _serialize_first_launch(func: KernelCallable, _prim_func: PrimFunc) -> KernelCallable:
    """Share the lazy host JIT and its device handles across concurrent first calls."""
    lock = Lock()
    initialized = False

    @wraps(func)
    def launch(*args, **kwargs):
        nonlocal initialized
        if not initialized:
            with lock:
                if not initialized:
                    result = func(*args, **kwargs)
                    initialized = True
                    return result
        return func(*args, **kwargs)

    return launch


def _is_hgrtc_available() -> bool:
    """Hgrtc, the PPU runtime-compilation backend, needs the PPU SDK (hgcc + libhggc.so)."""
    try:
        from tilelang.jit.adapter.hgrtc import is_hgrtc_available
    except ImportError:
        return False
    return is_hgrtc_available()


PPU_EXECUTION_BACKENDS = [
    ExecutionBackendSpec(
        "tvm_ffi",
        enable_host_codegen=True,
        enable_device_compile=True,
        supports_callee_allocated_outputs=True,
        wrap_callable=_serialize_first_launch,
    ),
    ExecutionBackendSpec("hgrtc", is_available=_is_hgrtc_available),
    ExecutionBackendSpec("cython"),
]
