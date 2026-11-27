#include "mla.hpp"

#include "ggml.h"

#include <cmath>
#include <limits>

namespace strata::gigachat4 {
namespace {

ggml_tensor * gated_norm(ggml_context * ctx, ggml_tensor * input, ggml_tensor * weight,
                         ggml_tensor * gate_up, ggml_tensor * gate_down, float eps) {
    auto * norm = ggml_mul(ctx, ggml_rms_norm(ctx, input, eps), weight);
    auto * gate = ggml_mul_mat(ctx, gate_up, norm);
    gate = ggml_mul_mat(ctx, gate_down, ggml_silu(ctx, gate));
    return ggml_scale(ctx, ggml_mul(ctx, norm, ggml_sigmoid(ctx, gate)), 2.0f);
}

ggml_tensor * project(ggml_context * ctx, ggml_tensor * weight, ggml_tensor * input, ggml_tensor * scale) {
    auto * out = ggml_mul_mat(ctx, weight, input);
    return scale ? ggml_mul(ctx, out, scale) : out;
}

ggml_tensor * rope(ggml_context * ctx, const MlaConfig & c, ggml_tensor * x,
                   ggml_tensor * positions, ggml_tensor * factors, int mode) {
    return ggml_rope_ext(ctx, x, positions, factors, c.n_rot, mode, c.rope_ctx_orig,
                         c.rope_freq_base, c.rope_freq_scale, c.yarn_ext_factor,
                         c.yarn_attn_factor, c.yarn_beta_fast, c.yarn_beta_slow);
}

float kq_scale(const MlaConfig & c) {
    // Undo llama's YaRN rotary amplitude adjustment before scaling the full QK dot product.
    // The denominator is the original head width, not the larger absorbed width.
    const float log_scale = std::log(1.0f / c.rope_freq_scale);
    const float attn_factor_orig = c.yarn_attn_factor * (1.0f + 0.1f * log_scale);
    const float mscale = attn_factor_orig * (1.0f + 0.1f * c.rope_yarn_log_mul * log_scale);
    return mscale * mscale / std::sqrt(static_cast<float>(c.n_qk_nope + c.n_rot));
}

ggml_tensor * rotate(ggml_context * ctx, ggml_tensor * x, ggml_tensor * matrix) {
    if (!matrix) return x;
    const int64_t n = matrix->ne[0];
    const auto rows = ggml_nelements(x) / n;
    auto * groups = ggml_is_contiguous(x) ? ggml_reshape_2d(ctx, x, n, rows) : ggml_cont_2d(ctx, x, n, rows);
    auto * rotated = ggml_mul_mat(ctx, matrix, groups);
    ggml_mul_mat_set_hint(rotated, GGML_HINT_SRC0_IS_HADAMARD);
    return ggml_reshape_4d(ctx, rotated, x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
}

bool is_cache(const ggml_tensor * cache, std::int64_t width) {
    return cache && cache->ne[0] == width &&
           ggml_is_matrix(cache) && ggml_is_contiguous(cache);
}

void append_cache(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * cache,
                  ggml_tensor * src, ggml_tensor * positions) {
    const auto width = cache->ne[0];
    auto * rows = ggml_view_2d(ctx, src, width, src->ne[2], src->nb[2], 0);
    ggml_build_forward_expand(graph, ggml_set_rows(ctx, cache, rows, positions));
}

ggml_tensor * select_mask(ggml_context * ctx, const MlaConfig & c, const MlaWeights & w,
                          const MlaState & state, ggml_tensor * cur, ggml_tensor * qr,
                          ggml_tensor * positions, ggml_tensor * mask) {
    const auto batch = cur->ne[1];
    auto * q = ggml_mul_mat(ctx, w.indexer_attn_q_b, qr);
    q = ggml_reshape_3d(ctx, q, c.indexer_head_size, c.indexer_n_head, batch);
    q = rope(ctx, c, q, positions, nullptr, GGML_ROPE_TYPE_NEOX);
    q = rotate(ctx, q, state.index_rotation);

    auto * weights = ggml_mul_mat(ctx, w.indexer_proj, cur);
    weights = ggml_scale(ctx, weights, 1.0f / std::sqrt(static_cast<float>(c.indexer_head_size * c.indexer_n_head)));

    // Padding and future keys have -inf scores. Keeping the tile width fixed lets
    // the same graph append at a new position without changing any tensor extents.
    auto * k = ggml_view_3d(ctx, state.index, c.indexer_head_size, 1, mask->ne[0],
                          state.index->nb[1], state.index->nb[1], 0);
    auto * scores = ggml_lightning_indexer(ctx, q, k, weights, mask);
    return ggml_top_k_mask(ctx, mask, ggml_top_k(ctx, scores, c.indexer_top_k), nullptr, nullptr, nullptr);
}

} // namespace

void append_mla_context(ggml_context * ctx, ggml_cgraph * graph, const MlaConfig & c,
                        const MlaWeights & w, const MlaState & state, ggml_tensor * hidden,
                        ggml_tensor * positions) {
    const auto batch = hidden->ne[1];
    auto * kv = ggml_mul_mat(ctx, w.wkv_a_mqa, hidden);
    auto * kv_latent = ggml_view_2d(ctx, kv, c.n_kv_lora, batch, kv->nb[1], 0);
    auto * k_pe = ggml_view_3d(ctx, kv, c.n_rot, 1, batch, kv->nb[1], kv->nb[1],
                              ggml_row_size(kv->type, c.n_kv_lora));
    k_pe = rope(ctx, c, k_pe, positions, w.rope_factors, GGML_ROPE_TYPE_NORMAL);
    kv_latent = gated_norm(ctx, kv_latent, w.attn_kv_a_norm, w.attn_kv_a_norm_gate_up, w.attn_kv_a_norm_gate_down, c.rms_eps);
    kv_latent = ggml_scale(ctx, kv_latent, std::sqrt(static_cast<float>(c.n_embd) / static_cast<float>(c.n_kv_lora)));
    auto * k_cur = ggml_concat(ctx, ggml_reshape_3d(ctx, kv_latent, c.n_kv_lora, 1, batch), k_pe, 0);
    append_cache(ctx, graph, state.kv, rotate(ctx, k_cur, state.kv_rotation), positions);
}

ggml_tensor * build_mla(ggml_context * ctx, ggml_cgraph * graph, const MlaConfig & c,
                        const MlaWeights & w, const MlaState & state, ggml_tensor * cur,
                        ggml_tensor * positions, std::int64_t start, ggml_tensor * mask) {
    const auto batch = cur->ne[1];
    const auto kv_width = c.n_kv_lora + c.n_rot;
    const auto head_width = c.n_qk_nope + c.n_rot;
    GGML_ASSERT(c.n_embd > 0 && c.n_head > 0 && c.n_q_lora > 0 && c.n_kv_lora > 0 && c.n_v > 0);
    GGML_ASSERT(c.n_qk_nope > 0 && c.n_rot > 0 && c.n_rot % 2 == 0);
    GGML_ASSERT(c.rope_freq_scale > 0.0f && c.yarn_ext_factor >= 0.0f);
    GGML_ASSERT(cur->ne[0] == c.n_embd && ggml_is_matrix(cur));
    GGML_ASSERT(batch > 0 && positions && positions->type == GGML_TYPE_I32 &&
                ggml_is_vector(positions) && positions->ne[0] == batch && ggml_is_contiguous(positions));
    GGML_ASSERT(is_cache(state.kv, kv_width));
    GGML_ASSERT(start >= 0 && batch <= state.kv->ne[1] && start <= state.kv->ne[1] - batch);
    const auto active = start + batch;
    GGML_ASSERT(active <= std::numeric_limits<std::int32_t>::max());
    const auto padded = (active + mla_flash_kv_alignment - 1) / mla_flash_kv_alignment * mla_flash_kv_alignment;
    GGML_ASSERT(padded <= state.kv->ne[1] && padded <= std::numeric_limits<std::int32_t>::max());
    GGML_ASSERT(mask && (mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32) &&
                mask->ne[0] == padded && mask->ne[1] == batch && ggml_is_matrix(mask) && ggml_is_contiguous(mask));

    auto * qr = ggml_mul_mat(ctx, w.wq_a, cur);
    qr = gated_norm(ctx, qr, w.attn_q_a_norm, w.attn_q_a_norm_gate_up, w.attn_q_a_norm_gate_down, c.rms_eps);
    qr = ggml_scale(ctx, qr, std::sqrt(static_cast<float>(c.n_embd) / static_cast<float>(c.n_q_lora)));
    auto * q = ggml_mul_mat(ctx, w.wq_b, qr);
    const auto q_head_stride = ggml_row_size(q->type, head_width);
    auto * q_nope = ggml_view_3d(ctx, q, c.n_qk_nope, c.n_head, batch, q_head_stride, q->nb[1], 0);
    auto * q_pe = ggml_view_3d(ctx, q, c.n_rot, c.n_head, batch, q_head_stride, q->nb[1],
                              ggml_row_size(q->type, c.n_qk_nope));
    q_pe = rope(ctx, c, q_pe, positions, w.rope_factors, GGML_ROPE_TYPE_NORMAL);

    // Absorb the key up-projection into Q, leaving one shared KV head in the cache.
    q_nope = ggml_mul_mat(ctx, w.wk_b, ggml_permute(ctx, q_nope, 0, 2, 1, 3));
    auto * q_cur = ggml_concat(ctx, ggml_permute(ctx, q_nope, 0, 2, 1, 3), q_pe, 0);

    // Cache read views do not depend on the writes in ggml, so expand the writes first.
    q_cur = rotate(ctx, q_cur, state.kv_rotation);
    append_mla_context(ctx, graph, c, w, state, cur, positions);
    const bool has_index = w.indexer_attn_q_b != nullptr;
    if (has_index) {
        GGML_ASSERT(c.indexer_top_k > 0 && c.indexer_head_size >= c.n_rot && c.indexer_n_head > 0);
        GGML_ASSERT(is_cache(state.index, c.indexer_head_size) && padded <= state.index->ne[1]);
        auto * ik = ggml_mul_mat(ctx, w.indexer_attn_k, cur);
        ik = ggml_mul(ctx, ggml_rms_norm(ctx, ik, 1e-6f), w.indexer_k_norm);
        ik = ggml_reshape_3d(ctx, ik, c.indexer_head_size, 1, batch);
        // The checkpoint's NeoX RoPE precedes any optional cache-basis rotation.
        ik = rope(ctx, c, ik, positions, nullptr, GGML_ROPE_TYPE_NEOX);
        append_cache(ctx, graph, state.index, rotate(ctx, ik, state.index_rotation), positions);
    }

    if (mask->type != GGML_TYPE_F16) {
        mask = ggml_cast(ctx, mask, GGML_TYPE_F16);
    }
    const bool sparse = has_index && active > c.indexer_top_k;
    if (sparse) mask = select_mask(ctx, c, w, state, cur, qr, positions, mask);

    auto * k = ggml_view_2d(ctx, state.kv, kv_width, padded, state.kv->nb[1], 0);
    // The 576/512 CUDA flash kernel reads V from the latent prefix of K.
    auto * v = ggml_view_2d(ctx, k, c.n_kv_lora, padded, k->nb[1], 0);
    auto * out = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q_cur, 0, 2, 1, 3), k, v, mask,
                                     kq_scale(c), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    if (sparse) ggml_flash_attn_ext_set_n_kv_max(out, c.indexer_top_k);
    // The same normalized Hadamard transform is its own inverse.
    out = rotate(ctx, out, state.kv_rotation);

    // Attention returns [kv_lora, head, batch]; apply the value up-projection
    // per head, then flatten before the output gate.
    out = ggml_mul_mat(ctx, w.wv_b, ggml_permute(ctx, out, 0, 2, 1, 3));
    out = ggml_cont_2d(ctx, ggml_permute(ctx, out, 0, 2, 1, 3), c.n_v * c.n_head, batch);
    auto * gate = ggml_sigmoid(ctx, project(ctx, w.wqkv_gate, cur, w.wqkv_gate_s));
    return project(ctx, w.wo, ggml_mul(ctx, out, gate), w.wo_s);
}

} // namespace strata::gigachat4
