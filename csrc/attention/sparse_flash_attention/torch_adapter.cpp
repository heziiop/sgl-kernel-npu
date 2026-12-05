// BSD 3-Clause License
// Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

// Framework bridge for the migrated sparse flash attention operator. Validation
// and output shapes mirror the legacy Host wrapper; all computation stays in the
// copied Device kernel.

#include "aclnn_runtime.h"
#include "aclnn_sgl_sparse_flash_attention.h"
#include "op_kernel/sparse_flash_attention_tiling_data.h"

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr int64_t kTndDimensions = 3;
constexpr int64_t kBsndDimensions = 4;

aclDataType ToAclType(const at::Tensor &tensor)
{
    switch (tensor.scalar_type()) {
        case at::kHalf:
            return ACL_FLOAT16;
        case at::kBFloat16:
            return ACL_BF16;
        case at::kFloat:
            return ACL_FLOAT;
        case at::kInt:
            return ACL_INT32;
        case at::kByte:
            return ACL_UINT8;
        case at::kChar:
            return ACL_INT8;
        default:
            TORCH_CHECK(false, "sparse_flash_attention does not support dtype ", tensor.scalar_type());
            return ACL_FLOAT;
    }
}

void CheckTensor(const at::Tensor &tensor, const at::Tensor &query, const char *name)
{
    TORCH_CHECK(tensor.device().type() == query.device().type() && tensor.device().index() == query.device().index(),
                name, " must be on the same device as query");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void CheckOptionalTensor(const c10::optional<at::Tensor> &tensor, const at::Tensor &query, const char *name)
{
    if (tensor.has_value()) {
        CheckTensor(*tensor, query, name);
    }
}

c10::optional<at::Tensor> ContiguousOptional(const c10::optional<at::Tensor> &tensor)
{
    if (!tensor.has_value()) {
        return c10::nullopt;
    }
    return tensor->contiguous();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> MakeOutputs(const at::Tensor &query, const at::Tensor &key,
                                                           c10::string_view layout_query, c10::string_view layout_kv,
                                                           bool return_softmax_lse)
{
    TORCH_CHECK(query.scalar_type() == at::kHalf || query.scalar_type() == at::kBFloat16,
                "sparse_flash_attention: query must be float16 or bfloat16");
    TORCH_CHECK(query.device().type() == c10::DeviceType::PrivateUse1,
                "sparse_flash_attention: query must be an NPU tensor");

    const std::string query_layout(layout_query);
    const std::string kv_layout(layout_kv);
    TORCH_CHECK(query_layout == "BSND" || query_layout == "TND", "layout_query must be BSND or TND, but got ",
                query_layout);
    TORCH_CHECK(query.numel() > 0, "query must not be empty");
    TORCH_CHECK(key.numel() > 0, "key must not be empty");

    at::Tensor attention_out;
    at::Tensor softmax_max;
    at::Tensor softmax_sum;
    if (query_layout == "TND") {
        TORCH_CHECK(query.dim() == kTndDimensions, "query must be 3D for TND layout, but got ", query.dim(),
                    " dimensions");
        attention_out = at::empty(query.sizes(), query.options());
        if (return_softmax_lse) {
            TORCH_CHECK(key.dim() >= kTndDimensions,
                        "key must have at least 3 dimensions when return_softmax_lse is enabled");
            const int64_t kv_heads = kv_layout == "PA_BSND" ? key.size(2) : key.size(1);
            TORCH_CHECK(kv_heads > 0 && query.size(1) % kv_heads == 0,
                        "query head count must be divisible by KV head count");
            const std::array<int64_t, 3> softmax_shape = {kv_heads, query.size(0), query.size(1) / kv_heads};
            softmax_max = at::empty(softmax_shape, query.options().dtype(at::kFloat));
            softmax_sum = at::empty(softmax_shape, query.options().dtype(at::kFloat));
        }
    } else {
        TORCH_CHECK(query.dim() == kBsndDimensions, "query must be 4D for BSND layout, but got ", query.dim(),
                    " dimensions");
        attention_out = at::empty(query.sizes(), query.options());
        if (return_softmax_lse) {
            TORCH_CHECK(key.dim() >= kBsndDimensions,
                        "key must have at least 4 dimensions when return_softmax_lse is enabled");
            const int64_t kv_heads = key.size(2);
            TORCH_CHECK(kv_heads > 0 && query.size(2) % kv_heads == 0,
                        "query head count must be divisible by KV head count");
            const std::array<int64_t, 4> softmax_shape = {query.size(0), kv_heads, query.size(1),
                                                          query.size(2) / kv_heads};
            softmax_max = at::empty(softmax_shape, query.options().dtype(at::kFloat));
            softmax_sum = at::empty(softmax_shape, query.options().dtype(at::kFloat));
        }
    }

    if (!return_softmax_lse) {
        // Keep a valid data pointer for ACLNN while exposing the legacy empty output.
        softmax_max = at::empty({1}, query.options().dtype(at::kFloat)).narrow(0, 0, 0);
        softmax_sum = at::empty({1}, query.options().dtype(at::kFloat)).narrow(0, 0, 0);
    }
    return {attention_out, softmax_max, softmax_sum};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sparse_flash_attention_impl(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &value, const at::Tensor &sparse_indices,
    double scale_value, const c10::optional<at::Tensor> &block_table,
    const c10::optional<at::Tensor> &actual_seq_lengths_query, const c10::optional<at::Tensor> &actual_seq_lengths_kv,
    const c10::optional<at::Tensor> &query_rope, const c10::optional<at::Tensor> &key_rope, int64_t sparse_block_size,
    c10::string_view layout_query, c10::string_view layout_kv, int64_t sparse_mode, int64_t pre_tokens,
    int64_t next_tokens, int64_t attention_mode, bool return_softmax_lse, bool packedKv,
    const c10::optional<at::Tensor> &key2 = c10::nullopt,
    const c10::optional<at::Tensor> &sparse_indices2 = c10::nullopt,
    const c10::optional<at::Tensor> &block_table2 = c10::nullopt)
{
    const auto query_input = query.contiguous();
    const auto key_input = key.contiguous();
    const auto value_input = packedKv ? key_input : value.contiguous();
    const auto sparse_indices_input = sparse_indices.contiguous();
    const auto block_table_input = ContiguousOptional(block_table);
    const auto actual_seq_lengths_query_input = ContiguousOptional(actual_seq_lengths_query);
    const auto actual_seq_lengths_kv_input = ContiguousOptional(actual_seq_lengths_kv);
    const auto query_rope_input = ContiguousOptional(query_rope);
    const auto key_rope_input = ContiguousOptional(key_rope);
    const auto key2_input = ContiguousOptional(key2);
    const auto sparse_indices2_input = ContiguousOptional(sparse_indices2);
    const auto block_table2_input = ContiguousOptional(block_table2);

    TORCH_CHECK(query_input.numel() > 0, "query must not be empty");
    TORCH_CHECK(key_input.numel() > 0, "key must not be empty");
    TORCH_CHECK(value_input.numel() > 0, "value must not be empty");
    TORCH_CHECK(sparse_indices_input.numel() > 0, "sparse_indices must not be empty");
    TORCH_CHECK(sparse_indices_input.scalar_type() == at::kInt, "sparse_indices must be int32");
    TORCH_CHECK(packedKv || (key_input.scalar_type() == query_input.scalar_type() &&
                             value_input.scalar_type() == query_input.scalar_type()),
                "key and value dtypes must match query");
    auto checkInt32 = [](const c10::optional<at::Tensor> &tensor, const char *name) {
        TORCH_CHECK(!tensor.has_value() || tensor->scalar_type() == at::kInt, name, " must be int32");
    };
    checkInt32(block_table_input, "block_table");
    checkInt32(actual_seq_lengths_query_input, "actual_seq_lengths_query");
    checkInt32(actual_seq_lengths_kv_input, "actual_seq_lengths_kv");
    TORCH_CHECK(!query_rope_input.has_value() || query_rope_input->scalar_type() == query_input.scalar_type(),
                "query_rope dtype must match query");
    TORCH_CHECK(!key_rope_input.has_value() || key_rope_input->scalar_type() == key_input.scalar_type(),
                "key_rope dtype must match key");
    CheckTensor(query_input, query_input, "query");
    CheckTensor(key_input, query_input, "key");
    CheckTensor(value_input, query_input, "value");
    CheckTensor(sparse_indices_input, query_input, "sparse_indices");
    CheckOptionalTensor(block_table_input, query_input, "block_table");
    CheckOptionalTensor(actual_seq_lengths_query_input, query_input, "actual_seq_lengths_query");
    CheckOptionalTensor(actual_seq_lengths_kv_input, query_input, "actual_seq_lengths_kv");
    CheckOptionalTensor(query_rope_input, query_input, "query_rope");
    CheckOptionalTensor(key_rope_input, query_input, "key_rope");
    CheckOptionalTensor(key2_input, query_input, "key2");
    CheckOptionalTensor(sparse_indices2_input, query_input, "sparse_indices2");
    CheckOptionalTensor(block_table2_input, query_input, "block_table2");
    TORCH_CHECK(key2_input.has_value() == sparse_indices2_input.has_value() &&
                    key2_input.has_value() == block_table2_input.has_value(),
                "key2, sparse_indices2 and block_table2 must be provided together");

    const std::string query_layout(layout_query);
    const std::string kv_layout(layout_kv);
    const c10::DeviceGuard deviceGuard(query_input.device());
    auto [attention_out, softmax_max, softmax_sum] =
        MakeOutputs(query_input, key_input, query_layout, kv_layout, return_softmax_lse);

    auto descriptor = [](const at::Tensor &tensor) { return sgl_cann::tensor_descriptor(tensor, ToAclType(tensor)); };
    auto optionalDescriptor = [&descriptor](const c10::optional<at::Tensor> &tensor) -> std::shared_ptr<aclTensor> {
        if (!tensor.has_value()) {
            return {};
        }
        return descriptor(*tensor);
    };

    auto queryDesc = descriptor(query_input);
    auto keyDesc = descriptor(key_input);
    auto valueDesc = descriptor(value_input);
    auto sparseIndicesDesc = descriptor(sparse_indices_input);
    auto blockTableDesc = optionalDescriptor(block_table_input);
    auto actualSeqLengthsQueryDesc = optionalDescriptor(actual_seq_lengths_query_input);
    auto actualSeqLengthsKvDesc = optionalDescriptor(actual_seq_lengths_kv_input);
    auto queryRopeDesc = optionalDescriptor(query_rope_input);
    auto keyRopeDesc = optionalDescriptor(key_rope_input);
    auto key2Desc = optionalDescriptor(key2_input);
    auto sparseIndices2Desc = optionalDescriptor(sparse_indices2_input);
    auto blockTable2Desc = optionalDescriptor(block_table2_input);
    auto attentionOutDesc = descriptor(attention_out);
    auto softmaxMaxDesc = descriptor(softmax_max);
    auto softmaxSumDesc = descriptor(softmax_sum);

    static auto workspaceQuery = reinterpret_cast<decltype(&aclnnSglSparseFlashAttentionGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglSparseFlashAttentionGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglSparseFlashAttention)>(
        sgl_cann::op_api_symbol("aclnnSglSparseFlashAttention"));
    // The generated ACLNN interface exposes string attributes as mutable
    // char*, so keep writable copies of the exact layout names.
    std::string layoutQueryString(query_layout);
    std::string layoutKvString(kv_layout);
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    const auto status =
        workspaceQuery(queryDesc.get(), keyDesc.get(), valueDesc.get(), sparseIndicesDesc.get(), blockTableDesc.get(),
                       actualSeqLengthsQueryDesc.get(), actualSeqLengthsKvDesc.get(), queryRopeDesc.get(),
                       keyRopeDesc.get(), key2Desc.get(), sparseIndices2Desc.get(), blockTable2Desc.get(),
                       static_cast<float>(scale_value), sparse_block_size, layoutQueryString.data(),
                       layoutKvString.data(), sparse_mode, pre_tokens, next_tokens, attention_mode, return_softmax_lse,
                       attentionOutDesc.get(), softmaxMaxDesc.get(), softmaxSumDesc.get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "sparse_flash_attention workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "ACLNN workspace size exceeds the Tensor allocation limit");

    auto workspace = at::empty({static_cast<int64_t>(workspaceSize)}, query_input.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream();
    std::vector<at::Tensor> tensors{query_input,   key_input,   value_input, sparse_indices_input,
                                    attention_out, softmax_max, softmax_sum, workspace};
    for (const auto *tensor :
         {&block_table_input, &actual_seq_lengths_query_input, &actual_seq_lengths_kv_input, &query_rope_input,
          &key_rope_input, &key2_input, &sparse_indices2_input, &block_table2_input}) {
        if (tensor->has_value()) {
            tensors.push_back(**tensor);
        }
    }
    auto aclStream = stream.stream(false);

    std::vector<std::shared_ptr<aclTensor>> descriptors{queryDesc,
                                                        keyDesc,
                                                        valueDesc,
                                                        sparseIndicesDesc,
                                                        blockTableDesc,
                                                        actualSeqLengthsQueryDesc,
                                                        actualSeqLengthsKvDesc,
                                                        queryRopeDesc,
                                                        keyRopeDesc,
                                                        key2Desc,
                                                        sparseIndices2Desc,
                                                        blockTable2Desc,
                                                        attentionOutDesc,
                                                        softmaxMaxDesc,
                                                        softmaxSumDesc};
    auto launch = [tensors, descriptors, layoutQueryString, layoutKvString, workspace, workspaceSize, executor,
                   aclStream]() -> int {
        const auto result = execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "sparse_flash_attention ACLNN execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglSparseFlashAttention", launch);
    return {attention_out, softmax_max, softmax_sum};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sgl_sparse_flash_attention(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &value, const at::Tensor &sparse_indices,
    double scale_value, const c10::optional<at::Tensor> &block_table,
    const c10::optional<at::Tensor> &actual_seq_lengths_query, const c10::optional<at::Tensor> &actual_seq_lengths_kv,
    const c10::optional<at::Tensor> &query_rope, const c10::optional<at::Tensor> &key_rope, int64_t sparse_block_size,
    c10::string_view layout_query, c10::string_view layout_kv, int64_t sparse_mode, int64_t pre_tokens,
    int64_t next_tokens, int64_t attention_mode, bool return_softmax_lse)
{
    return sparse_flash_attention_impl(query, key, value, sparse_indices, scale_value, block_table,
                                       actual_seq_lengths_query, actual_seq_lengths_kv, query_rope, key_rope,
                                       sparse_block_size, layout_query, layout_kv, sparse_mode, pre_tokens, next_tokens,
                                       attention_mode, return_softmax_lse, false);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sgl_kv_quant_sparse_flash_attention(
    const at::Tensor &query, const at::Tensor &query_rope, const at::Tensor &packed_kv,
    const at::Tensor &sparse_indices, const at::Tensor &block_table, const at::Tensor &actual_seq_lengths_query,
    const at::Tensor &actual_seq_lengths_kv, double scale_value, bool return_softmax_lse)
{
    TORCH_CHECK(query.scalar_type() == at::kBFloat16 && query.dim() == 3 && query.size(2) == kSfaPackedKvLatentDim,
                "packed sparse attention requires BF16 query [tokens, heads, ", kSfaPackedKvLatentDim, "]");
    TORCH_CHECK(query_rope.dim() == 3 && query_rope.size(0) == query.size(0) && query_rope.size(1) == query.size(1) &&
                    (query_rope.size(2) == 0 || query_rope.size(2) == kSfaPackedKvRopeDim),
                "query_rope must match query with a last dimension of 0 or ", kSfaPackedKvRopeDim);
    TORCH_CHECK(query_rope.scalar_type() == query.scalar_type() && query_rope.device() == query.device(),
                "query_rope dtype and device must match query");
    const bool hasRope = query_rope.size(2) != 0;
    const auto rowBytes = hasRope ? kSfaPackedKvBytes : kSfaPackedKvNoRopeBytes;
    TORCH_CHECK((packed_kv.scalar_type() == at::kByte || packed_kv.scalar_type() == at::kChar) &&
                    packed_kv.dim() == 4 && packed_kv.size(2) == 1 && packed_kv.size(3) == rowBytes,
                "packed KV must be uint8 (E4M3) or int8 [pages, page_size, 1, ", rowBytes, "]");
    // The Cube consumes separate latent and RoPE tensors. Synthesize only the query-side zeros here.
    const c10::DeviceGuard deviceGuard(query.device());
    const auto ropeInput =
        hasRope ? query_rope : at::zeros({query.size(0), query.size(1), kSfaPackedKvRopeDim}, query.options());
    return sparse_flash_attention_impl(query, packed_kv, packed_kv, sparse_indices, scale_value, block_table,
                                       actual_seq_lengths_query, actual_seq_lengths_kv, ropeInput, c10::nullopt, 1,
                                       "TND", "PA_BSND", 0, INT64_MAX, INT64_MAX, 2, return_softmax_lse, true);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sgl_kv_quant_dual_bank_sparse_flash_attention(
    const at::Tensor &query, const at::Tensor &query_rope, const at::Tensor &prefix_kv, const at::Tensor &current_kv,
    const at::Tensor &topk_indices, const at::Tensor &window_indices, const at::Tensor &block_table,
    const at::Tensor &current_block_table, const at::Tensor &actual_seq_lengths_query,
    const at::Tensor &actual_seq_lengths_kv, double scale_value, bool return_softmax_lse)
{
    TORCH_CHECK(query.device().type() == c10::DeviceType::PrivateUse1 && query.dim() == 3 &&
                    query.scalar_type() == at::kBFloat16 && query.size(1) == 64 &&
                    query.size(2) == kSfaPackedKvLatentDim,
                "dual-bank packed attention requires BF16 NPU query [T,64,512]");
    TORCH_CHECK(std::isfinite(static_cast<float>(scale_value)) && static_cast<float>(scale_value) > 0,
                "scale_value must be positive and finite in float32");
    TORCH_CHECK(query_rope.dim() == 3 && query_rope.size(0) == query.size(0) && query_rope.size(1) == query.size(1) &&
                    (query_rope.size(2) == 0 || query_rope.size(2) == kSfaPackedKvRopeDim) &&
                    query_rope.device() == query.device() && query_rope.scalar_type() == at::kBFloat16,
                "query_rope must be [T,H,64] or [T,H,0]");
    const bool hasRope = query_rope.size(2) != 0;
    const auto rowBytes = hasRope ? kSfaPackedKvBytes : kSfaPackedKvNoRopeBytes;
    for (const auto *pool : {&prefix_kv, &current_kv}) {
        TORCH_CHECK(pool->scalar_type() == at::kByte && pool->dim() == 4 && pool->is_contiguous() &&
                        pool->size(0) > 0 && pool->size(1) == prefix_kv.size(1) && pool->size(2) == 1 &&
                        pool->size(3) == rowBytes,
                    "both packed KV banks must use matching contiguous UINT8 PA_BSND records");
    }
    TORCH_CHECK(topk_indices.dim() == 3 && topk_indices.size(0) == query.size(0) && topk_indices.size(1) == 1 &&
                    topk_indices.size(2) == kSfaDualBankTopK,
                "topk_indices must be [T,1,2048]");
    TORCH_CHECK(window_indices.dim() == 3 && window_indices.size(0) == query.size(0) && window_indices.size(1) == 1 &&
                    window_indices.size(2) == kSfaDualBankWindow && window_indices.scalar_type() == at::kInt,
                "window_indices must be [T,1,128]");
    TORCH_CHECK(block_table.dim() == 2 && current_block_table.dim() == 2 && block_table.size(0) > 0 &&
                    current_block_table.size(0) == block_table.size(0) && block_table.size(1) > 0 &&
                    current_block_table.size(1) > 0 && current_block_table.scalar_type() == at::kInt,
                "both block tables must be INT32 and share the request count");
    const auto batch = block_table.size(0);
    TORCH_CHECK(actual_seq_lengths_query.sizes() == at::IntArrayRef({batch}) &&
                    actual_seq_lengths_kv.sizes() == at::IntArrayRef({batch}),
                "both length tensors must have shape [B]");
    const c10::DeviceGuard deviceGuard(query.device());
    const auto ropeInput =
        hasRope ? query_rope : at::zeros({query.size(0), query.size(1), kSfaPackedKvRopeDim}, query.options());
    return sparse_flash_attention_impl(query, prefix_kv, prefix_kv, topk_indices, scale_value, block_table,
                                       actual_seq_lengths_query, actual_seq_lengths_kv, ropeInput, c10::nullopt, 1,
                                       "TND", "PA_BSND", 0, INT64_MAX, INT64_MAX, 2, return_softmax_lse, true,
                                       current_kv, window_indices, current_block_table);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "sgl_sparse_flash_attention(Tensor query, Tensor key, Tensor value, Tensor sparse_indices, "
        "float scale_value, *, Tensor? block_table=None, Tensor? actual_seq_lengths_query=None, "
        "Tensor? actual_seq_lengths_kv=None, Tensor? query_rope=None, Tensor? key_rope=None, "
        "int sparse_block_size=1, str layout_query='BSND', str layout_kv='BSND', int sparse_mode=3, "
        "int pre_tokens=9223372036854775807, int next_tokens=9223372036854775807, "
        "int attention_mode=2, bool return_softmax_lse=False) "
        "-> (Tensor attention_out, Tensor softmax_max, Tensor softmax_sum)");
    m.def(
        "kv_quant_sparse_flash_attention(Tensor query, Tensor query_rope, Tensor packed_kv, "
        "Tensor sparse_indices, Tensor block_table, Tensor actual_seq_lengths_query, "
        "Tensor actual_seq_lengths_kv, float scale_value, *, bool return_softmax_lse=True) "
        "-> (Tensor, Tensor, Tensor)");
    m.def(
        "kv_quant_dual_bank_sparse_flash_attention(Tensor query, Tensor query_rope, Tensor prefix_kv, "
        "Tensor current_kv, Tensor topk_indices, Tensor window_indices, Tensor block_table, "
        "Tensor current_block_table, Tensor actual_seq_lengths_query, Tensor actual_seq_lengths_kv, "
        "float scale_value, *, bool return_softmax_lse=True) -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgl_sparse_flash_attention", &sgl_sparse_flash_attention);
    m.impl("kv_quant_sparse_flash_attention", &sgl_kv_quant_sparse_flash_attention);
    m.impl("kv_quant_dual_bank_sparse_flash_attention", &sgl_kv_quant_dual_bank_sparse_flash_attention);
}
