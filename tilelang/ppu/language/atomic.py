from __future__ import annotations

from tilelang.language import atomic as common_atomic

_PPU_ATOMIC_DTYPES = frozenset(("int32", "uint32", "int64", "uint64", "float32", "float64"))
_PPU_ATOMIC_MEMORY_ORDERS = {
    "atomic_add": frozenset(common_atomic._MEMORY_ORDER_ID_MAP),
    "atomic_load": common_atomic._ATOMIC_LOAD_MEMORY_ORDERS,
    "atomic_store": common_atomic._ATOMIC_STORE_MEMORY_ORDERS,
}

__all__ = ["atomic_add", "atomic_load", "atomic_store"]


def _validate_ppu_atomic_type(operation: str, dtype: object, scope: str) -> None:
    dtype_name = str(dtype)
    if dtype_name not in _PPU_ATOMIC_DTYPES:
        supported = ", ".join(sorted(_PPU_ATOMIC_DTYPES))
        raise TypeError(
            f"PPU {scope}-scope {operation} does not support dtype {dtype_name!r}; expected 32/64-bit integers or floats: {supported}"
        )


def _validate_ppu_atomic_order(operation: str, memory_order: str, scope: str) -> None:
    supported_orders = _PPU_ATOMIC_MEMORY_ORDERS[operation]
    if not isinstance(memory_order, str) or memory_order not in supported_orders:
        supported = ", ".join(sorted(supported_orders))
        raise ValueError(f"PPU {scope}-scope {operation} does not support memory_order={memory_order!r}; expected one of: {supported}")


def atomic_add(dst, value, memory_order=None, return_prev=False, annotations=None, scope="device", **kwargs):
    if kwargs:
        raise NotImplementedError(f"Unsupported PPU atomic_add keyword arguments: {', '.join(kwargs)}")
    if scope in ("block", "system"):
        _validate_ppu_atomic_type("atomic_add", dst.dtype, scope)
        _validate_ppu_atomic_order("atomic_add", "relaxed" if memory_order is None else memory_order, scope)
    return common_atomic.atomic_add(dst, value, memory_order, return_prev, annotations, scope)


def atomic_load(src, memory_order="seq_cst", scope="device"):
    if scope == "system":
        _validate_ppu_atomic_type("atomic_load", src.dtype, scope)
    if scope in ("block", "system"):
        _validate_ppu_atomic_order("atomic_load", memory_order, scope)
    return common_atomic.atomic_load(src, memory_order, scope)


def atomic_store(dst, src, memory_order="seq_cst", scope="device"):
    if scope == "system":
        _validate_ppu_atomic_type("atomic_store", dst.dtype, scope)
    if scope in ("block", "system"):
        _validate_ppu_atomic_order("atomic_store", memory_order, scope)
    return common_atomic.atomic_store(dst, src, memory_order, scope)
