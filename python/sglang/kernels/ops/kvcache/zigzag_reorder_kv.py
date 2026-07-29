from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_zigzag_reorder_kv_module(dtype: torch.dtype, use_pdl: bool) -> Module:
    args = make_cpp_args(dtype, use_pdl)
    return load_jit(
        "zigzag_reorder_kv",
        *args,
        cuda_files=["kvcache/zigzag_reorder_kv.cuh"],
        cuda_wrappers=[
            (
                "split_zigzag_gathered_kv",
                f"SplitZigzagGatheredKv<{args}>::run",
            )
        ],
    )


def split_zigzag_gathered_kv(
    gathered_kv: torch.Tensor,
    natural_offsets: torch.Tensor,
    source_offsets: torch.Tensor,
    *,
    k_dim: int,
    v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Restore natural zigzag token order while splitting gathered K and V."""
    if not gathered_kv.is_cuda:
        raise RuntimeError("gathered_kv must be a CUDA tensor")
    if gathered_kv.dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError(
            f"Unsupported dtype {gathered_kv.dtype}. Supported: bfloat16, float16"
        )
    if gathered_kv.ndim < 2:
        raise RuntimeError("gathered_kv must have at least two dimensions")
    if gathered_kv.shape[-1] != k_dim + v_dim:
        raise RuntimeError(
            "gathered_kv last dimension must equal k_dim + v_dim, got "
            f"{gathered_kv.shape[-1]} vs {k_dim} + {v_dim}"
        )
    if natural_offsets.dtype != torch.int32 or source_offsets.dtype != torch.int32:
        raise RuntimeError("zigzag segment offsets must use torch.int32")
    if natural_offsets.device != gathered_kv.device:
        raise RuntimeError("natural_offsets must be on the gathered_kv device")
    if source_offsets.device != gathered_kv.device:
        raise RuntimeError("source_offsets must be on the gathered_kv device")

    num_tokens = gathered_kv.shape[0]
    num_heads = 1
    for size in gathered_kv.shape[1:-1]:
        num_heads *= size
    key = torch.empty(
        (num_tokens, *gathered_kv.shape[1:-1], k_dim),
        dtype=gathered_kv.dtype,
        device=gathered_kv.device,
    )
    value = torch.empty(
        (num_tokens, *gathered_kv.shape[1:-1], v_dim),
        dtype=gathered_kv.dtype,
        device=gathered_kv.device,
    )

    module = _jit_zigzag_reorder_kv_module(gathered_kv.dtype, is_arch_support_pdl())
    module.split_zigzag_gathered_kv(
        gathered_kv.reshape(num_tokens, -1),
        key.reshape(num_tokens, -1),
        value.reshape(num_tokens, -1),
        natural_offsets,
        source_offsets,
        num_heads,
        k_dim,
        v_dim,
    )
    return key, value
