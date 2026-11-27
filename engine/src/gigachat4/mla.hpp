#pragma once

#include <cstdint>

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

namespace strata::gigachat4 {

// The CUDA 576/512 flash-attention kernel requires this KV alignment.
inline constexpr std::int64_t mla_flash_kv_alignment = 256;

struct MlaConfig {
    std::int64_t n_embd = 0;
    std::int64_t n_head = 0;
    std::int64_t n_q_lora = 0;
    std::int64_t n_kv_lora = 0;
    std::int64_t n_qk_nope = 0;
    int n_rot = 0;
    std::int64_t n_v = 0;
    std::int64_t indexer_n_head = 0;
    std::int64_t indexer_head_size = 0;
    int indexer_top_k = 0;
    float rms_eps = 0.0f;

    int rope_ctx_orig = 0;
    float rope_freq_base = 10000.0f;
    float rope_freq_scale = 1.0f;
    float yarn_ext_factor = 0.0f;
    float yarn_attn_factor = 1.0f; // effective factor passed to ggml_rope_ext
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float rope_yarn_log_mul = 0.0f;
};

struct MlaWeights {
    ggml_tensor * wq_a = nullptr;
    ggml_tensor * attn_q_a_norm = nullptr;
    ggml_tensor * attn_q_a_norm_gate_up = nullptr;
    ggml_tensor * attn_q_a_norm_gate_down = nullptr;
    ggml_tensor * wq_b = nullptr;
    ggml_tensor * wkv_a_mqa = nullptr;
    ggml_tensor * attn_kv_a_norm = nullptr;
    ggml_tensor * attn_kv_a_norm_gate_up = nullptr;
    ggml_tensor * attn_kv_a_norm_gate_down = nullptr;
    ggml_tensor * wk_b = nullptr;
    ggml_tensor * wv_b = nullptr;
    ggml_tensor * wqkv_gate = nullptr;
    ggml_tensor * wqkv_gate_s = nullptr;
    ggml_tensor * wo = nullptr;
    ggml_tensor * wo_s = nullptr;
    ggml_tensor * indexer_attn_q_b = nullptr; // null on layers without DSA
    ggml_tensor * indexer_attn_k = nullptr;
    ggml_tensor * indexer_k_norm = nullptr;
    ggml_tensor * indexer_proj = nullptr;
    ggml_tensor * rope_factors = nullptr; // for MLA, not the indexer
};

struct MlaState {
    ggml_tensor * kv = nullptr;     // [n_kv_lora + n_rot, capacity]; V aliases the latent prefix
    ggml_tensor * index = nullptr;  // [indexer_head_size, capacity], required only on DSA layers
    ggml_tensor * kv_rotation = nullptr;
    ggml_tensor * index_rotation = nullptr;
};

// Materialize compressed MLA keys (with the aliased value prefix) without
// computing queries, sparse indexing, or an attention output.
void append_mla_context(ggml_context * ctx, ggml_cgraph * graph, const MlaConfig & config,
                        const MlaWeights & weights, const MlaState & state, ggml_tensor * hidden,
                        ggml_tensor * positions);

// Appends a single sequence to rows [start, start + batch) and returns [n_embd, batch].
// `positions` is I32 [batch] with the physical append rows. `mask` is contiguous F16 or F32 [padded_context, batch],
// with padded_context = round_up(start + batch, mla_flash_kv_alignment), and -inf for
// masked/padded cells. The caller must zero-initialize the cache backing that padding.
// Cache writes are expanded into `graph` here; the caller expands the returned output.
ggml_tensor * build_mla(ggml_context * ctx, ggml_cgraph * graph, const MlaConfig & config,
                        const MlaWeights & weights, const MlaState & state, ggml_tensor * cur,
                        ggml_tensor * positions, std::int64_t start, ggml_tensor * mask);

} // namespace strata::gigachat4
