"""A5 dual-bank quantized sparse attention tests."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import require_test_impl
from tests.python.utils.standards import AccuracyStandard


def _inputs(rope_dim):
    generator = torch.Generator(device="cpu").manual_seed(941)
    tokens, page_size, heads = 4, 128, 64
    row_bytes = 656 if rope_dim else 528

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    def make_pool(pages):
        latent = (
            (randn(pages, page_size, 1, 512) * 0.5)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        pieces = [latent]
        if rope_dim:
            rope = (randn(pages, page_size, 1, 64) * 0.2).to(torch.bfloat16)
            pieces.append(rope.view(torch.uint8))
        scale = 0.25 + randn(pages, page_size, 1, 4).abs() * 0.1
        pieces.append(scale.view(torch.uint8))
        packed = torch.cat(pieces, dim=-1)
        assert packed.shape[-1] == row_bytes
        return packed.to("npu")

    query = (randn(tokens, heads, 512) * 0.3).to(torch.bfloat16).to("npu")
    query_rope = (randn(tokens, heads, rope_dim) * 0.3).to(torch.bfloat16).to("npu")
    topk = torch.full((tokens, 1, 2048), -1, dtype=torch.int32)
    window = torch.full((tokens, 1, 128), -1, dtype=torch.int32)
    # The second bank crosses the S2 tile boundary after compaction.
    topk[0, 0, :129] = torch.arange(129, dtype=torch.int32)
    window[0, 0, -4:] = torch.tensor([3, 5, 127, 128], dtype=torch.int32)
    # The second request only has current-bank keys, including an invalid page.
    window[1, 0, -4:] = torch.tensor([2, 7, 16, 128], dtype=torch.int32)
    # Row 2 has no candidates. Row 3 is graph padding with nonempty indices.
    topk[3, 0, 0] = window[3, 0, 0] = 1
    return {
        "query": query,
        "query_rope": query_rope,
        "prefix_kv": make_pool(2),
        "current_kv": make_pool(1),
        "topk_indices": topk.to("npu"),
        "window_indices": window.to("npu"),
        "block_table": torch.tensor([[1, 0], [0, -1]], dtype=torch.int32, device="npu"),
        "current_block_table": torch.tensor(
            [[0], [0]], dtype=torch.int32, device="npu"
        ),
        "actual_seq_lengths_query": torch.tensor(
            [1, 3], dtype=torch.int32, device="npu"
        ),
        "actual_seq_lengths_kv": torch.tensor(
            [143, 16], dtype=torch.int32, device="npu"
        ),
        "scale_value": 1.0 / 24,
    }


@pytest.mark.parametrize("rope_dim", [64, 0], ids=["rope64", "rope0"])
def test_dual_bank_matches_torch_native(rope_dim):
    from sgl_kernel_npu.operators.attention import (
        kv_quant_dual_bank_sparse_flash_attention,
    )

    require_test_impl(kv_quant_dual_bank_sparse_flash_attention, "ascendc")
    data = _inputs(rope_dim)
    check_accuracy(
        kv_quant_dual_bank_sparse_flash_attention,
        kwargs=data,
        standard={
            "torch.bfloat16": AccuracyStandard(atol=0.002, rtol=0.03),
            "torch.float32": AccuracyStandard(atol=0.002, rtol=0.002),
        },
    )


def test_dual_bank_without_stats_returns_empty_stats():
    from sgl_kernel_npu.operators.attention import (
        kv_quant_dual_bank_sparse_flash_attention,
    )

    require_test_impl(kv_quant_dual_bank_sparse_flash_attention, "ascendc")
    result = kv_quant_dual_bank_sparse_flash_attention(
        **_inputs(64), return_softmax_lse=False, impl="ascendc"
    )
    assert result[0].shape == (4, 64, 512)
    assert result[1].numel() == result[2].numel() == 0
