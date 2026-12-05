"""Fused quantized sparse attention over two independent KV banks on A5."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "attention.kv_quant_dual_bank_sparse_flash_attention"
_reference = None


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "ascendc", supported_generations={Generation.ARCH35})
def _ascendc_impl(*args, return_softmax_lse=True):
    return torch.ops.npu.kv_quant_dual_bank_sparse_flash_attention(
        *args, return_softmax_lse=return_softmax_lse
    )


@register_impl(_OP, "torch_native", supported_generations={Generation.ARCH35})
def _torch_native_impl(
    query,
    query_rope,
    prefix_kv,
    current_kv,
    topk_indices,
    window_indices,
    block_table,
    current_block_table,
    actual_seq_lengths_query,
    actual_seq_lengths_kv,
    scale_value,
    *,
    return_softmax_lse=True,
):
    global _reference
    if _reference is None:
        from ...implementation.torch_native.attention.kv_quant_dual_bank_sparse_flash_attention import (
            kv_quant_dual_bank_sparse_flash_attention as reference,
        )

        _reference = reference
    return _reference(
        query,
        query_rope,
        prefix_kv,
        current_kv,
        topk_indices,
        window_indices,
        block_table,
        current_block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        scale_value,
        return_softmax_lse=return_softmax_lse,
    )


@register_operator(_OP)
def kv_quant_dual_bank_sparse_flash_attention(
    query,
    query_rope,
    prefix_kv,
    current_kv,
    topk_indices,
    window_indices,
    block_table,
    current_block_table,
    actual_seq_lengths_query,
    actual_seq_lengths_kv,
    scale_value,
    *,
    return_softmax_lse=True,
    impl="auto",
):
    """Attend to top-k prefix entries and a current-bank causal window.

    The A5 backend fuses both banks into one kernel and one online softmax.
    Cache records follow the packed KV format accepted by
    ``kv_quant_sparse_flash_attention``. The fixed kernel contract is
    BF16 [T,64,512] queries, 2048 prefix indices, and 128 window indices.
    """
    implementation = get_impl_by_name(_OP, impl)
    if query.dim() != 3 or query.shape[1:] != (64, 512):
        raise ValueError("query must be [T, 64, 512]")
    tokens = query.shape[0]
    if tokens == 0:
        output = query.new_empty(query.shape)
        if not return_softmax_lse:
            empty = query.new_empty((0,), dtype=torch.float32)
            return output, empty, empty.clone()
        stats = query.new_empty((1, 0, query.shape[1]), dtype=torch.float32)
        return output, stats, stats.clone()
    for name, indices, width in (
        ("topk_indices", topk_indices, 2048),
        ("window_indices", window_indices, 128),
    ):
        if indices.dim() != 3 or indices.shape != (tokens, 1, width):
            raise ValueError(f"{name} must have shape [T, 1, {width}]")
    return implementation(
        query,
        query_rope,
        prefix_kv,
        current_kv,
        topk_indices,
        window_indices,
        block_table,
        current_block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        float(scale_value),
        return_softmax_lse=return_softmax_lse,
    )
