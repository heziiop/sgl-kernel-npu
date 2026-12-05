# kv_quant_dual_bank_sparse_flash_attention

## Hardware support

| Implementation | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `ascendc` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
kv_quant_dual_bank_sparse_flash_attention(
    query, query_rope,
    prefix_kv, current_kv,
    topk_indices, window_indices,
    block_table, current_block_table,
    actual_seq_lengths_query, actual_seq_lengths_kv, scale_value,
    *, return_softmax_lse=True, impl="auto",
)
```

The A5 AscendC implementation reads both packed KV banks in one kernel. It applies
one online softmax and one latent-value accumulation over the union of selected
prefix tokens and current-window tokens.

`query` is BF16 `[T,64,512]`. `query_rope` is BF16 `[T,64,64]`, or `[T,64,0]`
for RoPE0 records. Each cache is uint8 `[P,Bs,1,656]` with RoPE or
`[P,Bs,1,528]` without it. Record quantization follows
`kv_quant_sparse_flash_attention`. `topk_indices` and `window_indices` are
int32 `[T,1,2048]` and `[T,1,128]`, respectively. `block_table` and
`current_block_table` are int32 `[B,max_pages]` and map each bank's logical
pages to its own pool. Query lengths are cumulative ends. KV lengths are valid
per-request lengths.

Returns BF16 `[T,64,512]` output and FP32 softmax max/sum `[1,T,64]`. Empty
selections produce zero output, zero max, and zero sum, yielding negative-infinity
LSE. Set
`return_softmax_lse=False` to return empty statistics tensors.

The current A5 kernel is specialized for 64 query heads, D=512, top-2048 and
window-128. Build it for architecture 3510.
