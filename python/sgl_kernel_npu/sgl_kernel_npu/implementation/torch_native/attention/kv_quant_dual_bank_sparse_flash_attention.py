"""CPU accuracy reference for quantized dual-bank sparse attention."""

import torch


def _decode_pool(packed):
    packed = packed.detach().cpu()
    row_bytes = packed.shape[-1]
    latent_quant = packed[..., :512].contiguous().view(torch.float8_e4m3fn)
    scale_offset = row_bytes - 16
    scales = packed[..., scale_offset:].contiguous().view(torch.float32)
    scales = scales.reshape(*packed.shape[:3], 4, 1)
    latent = latent_quant.float().reshape(*packed.shape[:3], 4, 128)
    latent = (latent * scales).to(torch.bfloat16).flatten(-2).squeeze(-2)
    if row_bytes == 656:
        rope = packed[..., 512:640].contiguous().view(torch.bfloat16).squeeze(-2)
        return latent, rope
    return latent, torch.empty((*latent.shape[:-1], 0), dtype=torch.bfloat16)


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
):
    """Compute one reference softmax over both banks' selected candidates."""
    q = query.detach().cpu().float()
    qr = query_rope.detach().cpu().float()
    if qr.shape[-1]:
        q = torch.cat((q, qr), dim=-1)
    prefix_latent, prefix_rope = _decode_pool(prefix_kv)
    current_latent, current_rope = _decode_pool(current_kv)
    prefix_keys = torch.cat((prefix_latent, prefix_rope), dim=-1).flatten(0, 1).float()
    current_keys = (
        torch.cat((current_latent, current_rope), dim=-1).flatten(0, 1).float()
    )
    topk = topk_indices.detach().cpu().reshape(query.shape[0], -1)
    window = window_indices.detach().cpu().reshape(query.shape[0], -1)
    prefix_table = block_table.detach().cpu()
    current_table = current_block_table.detach().cpu()
    query_ends = actual_seq_lengths_query.detach().cpu().tolist()
    kv_lengths = actual_seq_lengths_kv.detach().cpu().tolist()
    output = torch.zeros((query.shape[0], query.shape[1], 512), dtype=torch.float32)
    maximum = torch.zeros((query.shape[0], query.shape[1]), dtype=torch.float32)
    total = torch.zeros_like(maximum)

    request = 0
    for token in range(query.shape[0]):
        while request + 1 < len(query_ends) and query_ends[request] <= token:
            request += 1
        if token >= query_ends[-1]:
            break
        prefix_rows = _selected_physical_rows(
            topk[token].tolist(),
            prefix_table[request],
            kv_lengths[request],
            prefix_latent.shape[0],
            prefix_kv.shape[1],
        )
        current_rows = _selected_physical_rows(
            window[token].tolist(),
            current_table[request],
            kv_lengths[request],
            current_latent.shape[0],
            current_kv.shape[1],
        )
        keys = torch.cat((prefix_keys[prefix_rows], current_keys[current_rows]), dim=0)
        if keys.shape[0] == 0:
            continue
        scores = torch.matmul(q[token], keys.transpose(0, 1)) * float(scale_value)
        row_max = scores.amax(dim=-1)
        probabilities = torch.exp(scores - row_max.unsqueeze(-1))
        row_sum = probabilities.sum(dim=-1)
        output[token] = (probabilities @ keys[:, :512]) / row_sum.unsqueeze(-1)
        maximum[token] = row_max
        total[token] = row_sum

    output = output.to(query.dtype).to(query.device)
    if not return_softmax_lse:
        empty = output.new_empty((0,), dtype=torch.float32)
        return output, empty, empty.clone()
    return (
        output,
        maximum.unsqueeze(0).to(query.device),
        total.unsqueeze(0).to(query.device),
    )


def _selected_physical_rows(indices, table, kv_length, pool_pages, page_size):
    rows = []
    for index in indices:
        if index < 0 or index >= kv_length:
            continue
        page, offset = divmod(index, page_size)
        if page >= table.numel():
            continue
        physical_page = int(table[page])
        if 0 <= physical_page < pool_pages:
            rows.append(physical_page * page_size + offset)
    return rows
