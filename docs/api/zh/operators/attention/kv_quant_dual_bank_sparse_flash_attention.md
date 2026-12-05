# kv_quant_dual_bank_sparse_flash_attention

## 硬件支持

| 实现 | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `ascendc` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 接口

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

A5 AscendC 实现通过一个 kernel 同时读取两个 packed KV bank，在两组候选 token
的并集上执行同一套 online softmax 和 latent value 累加。

`query` 为 BF16 `[T,64,512]`。带 RoPE 时 `query_rope` 为 BF16 `[T,64,64]`，
RoPE0 时为 `[T,64,0]`。KV cache 为 uint8 `[P,Bs,1,656]`（带 RoPE）或
`[P,Bs,1,528]`（RoPE0），记录格式与
`kv_quant_sparse_flash_attention` 相同。`topk_indices` 和 `window_indices`
分别为 int32 `[T,1,2048]`、`[T,1,128]`。两张 block table 分别映射两个
bank 的逻辑页到各自的物理 pool。Query 长度是累计结束位置，KV 长度是每个
请求的有效长度。

返回 BF16 `[T,64,512]` 输出和 FP32 `[1,T,64]` softmax max/sum。候选为空时
输出、max、sum 均为零，计算得到的 LSE 为负无穷。`return_softmax_lse=False` 时统计量为空。

当前 A5 kernel 固定支持 64 个 query heads、D=512、top-2048 和 window-128，
构建时需指定 architecture 3510。
