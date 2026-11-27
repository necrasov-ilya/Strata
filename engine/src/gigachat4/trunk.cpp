// GigaChat4 graph arithmetic follows llama.cpp's MIT-licensed implementation at
// 0541e50e2fd463b376a3332fd891243aa5ce9c6a (src/models/gigachat4.cpp).
#include "trunk.hpp"

#include "expert_bank.hpp"

#include "ggml.h"

#include <cmath>
#include <limits>

namespace strata::gigachat4 {
namespace {

ggml_tensor * gated_norm(ggml_context * ctx, ggml_tensor * x, const GatedNormWeights & w, float eps) {
    auto * norm = ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w.weight);
    auto * gate = ggml_mul_mat(ctx, w.down, ggml_silu(ctx, ggml_mul_mat(ctx, w.up, norm)));
    return ggml_scale(ctx, ggml_mul(ctx, norm, ggml_sigmoid(ctx, gate)), 2.0f);
}

ggml_tensor * activate(ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up, float limit) {
    return limit > 1e-6f ? ggml_swiglu_clamp(ctx, gate, up, limit) : ggml_swiglu_split(ctx, gate, up);
}

ggml_tensor * dense_ffn(ggml_context * ctx, ggml_tensor * x, const FeedForwardWeights & w, float limit) {
    auto * up = ggml_mul_mat(ctx, w.up, x);
    auto * gate = ggml_mul_mat(ctx, w.gate, x);
    return ggml_mul_mat(ctx, w.down, activate(ctx, gate, up, limit));
}

ggml_tensor * routed_ffn(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * x,
                         const Geometry & g, const Layer & layer, const RoutedWeights & w,
                         ExpertBank * expert_bank, ggml_backend_sched * sched, size_t il) {
    const auto batch = x->ne[1];
    const auto used = layer.experts_used;
    auto * probs = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w.router, x));
    // Correction bias controls selection, but does not enter the mixture weights.
    auto * ids = ggml_argsort_top_k(ctx, ggml_add(ctx, probs, w.correction), used);
    auto * weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, g.expert_count, batch), ids);
    if (g.expert_weights_norm) {
        auto * flat = ggml_reshape_2d(ctx, weights, used, batch);
        auto * total = ggml_clamp(ctx, ggml_sum_rows(ctx, flat), 6.103515625e-5f,
                                  std::numeric_limits<float>::infinity());
        weights = ggml_reshape_3d(ctx, ggml_div(ctx, flat, total), 1, used, batch);
    }
    if (g.expert_weights_scale != 1.0f) {
        weights = ggml_scale(ctx, weights, g.expert_weights_scale);
    }
    // Keep the router adjacent in the graph so the backend can fuse the routing ops.
    ggml_build_forward_expand(graph, weights);
    auto mats = w.experts;
    if (expert_bank && batch == 1) ids = expert_bank->remap(ctx, graph, sched, il, mats, ids);
    auto * in = ggml_reshape_3d(ctx, x, g.embedding_length, 1, batch);
    auto * up = ggml_mul_mat_id(ctx, mats.up, in, ids);
    auto * gate = ggml_mul_mat_id(ctx, mats.gate, in, ids);
    auto * active = activate(ctx, gate, up, layer.swiglu_clamp_exp);
    auto * experts = ggml_mul(ctx, ggml_mul_mat_id(ctx, mats.down, active, ids), weights);
    auto * result = ggml_view_2d(ctx, experts, g.embedding_length, batch, experts->nb[2], 0);
    for (uint32_t i = 1; i < used; ++i) {
        auto * row = ggml_view_2d(ctx, experts, g.embedding_length, batch, experts->nb[2], i * experts->nb[1]);
        result = ggml_add(ctx, result, row);
    }
    return used == 1 ? ggml_cont(ctx, result) : result;
}

ggml_tensor * recurrent(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * x,
                        const Geometry & g, const GdnWeights & w, const BlockState & state) {
    const int64_t batch = x->ne[1];
    const int64_t dim = g.ssm_state_size;
    const int64_t hk = g.ssm_group_count;
    const int64_t hv = g.ssm_time_step_rank;
    const int64_t inner = g.ssm_inner_size;
    const int64_t history = g.ssm_conv_kernel - 1;
    const int64_t channels = 2 * dim * hk + inner;
    auto * qkv = ggml_mul_mat(ctx, w.qkv, x);
    auto * conv_in = ggml_concat(ctx, state.conv, ggml_transpose(ctx, qkv), 0);
    auto * conv_tail = ggml_view_2d(ctx, conv_in, history, channels, conv_in->nb[1], batch * conv_in->nb[0]);
    ggml_build_forward_expand(graph, ggml_cpy(ctx, conv_tail, state.conv));
    auto * conv = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, w.conv));
    const auto head_stride = ggml_row_size(conv->type, dim);
    auto * q = ggml_view_3d(ctx, conv, dim, hk, batch, head_stride, conv->nb[1], 0);
    auto * k = ggml_view_3d(ctx, conv, dim, hk, batch, head_stride, conv->nb[1], head_stride * hk);
    auto * v = ggml_view_3d(ctx, conv, dim, hv, batch, head_stride, conv->nb[1], 2 * head_stride * hk);
    auto unit = [&](ggml_tensor * t) {
        auto * y = ggml_scale(ctx, ggml_rms_norm(ctx, t, 1e-6f / float(dim)), 1.0f / std::sqrt(float(dim)));
        if (hk == hv) return y;
        y = ggml_reshape_4d(ctx, y, dim, 1, hk, batch);
        return ggml_reshape_3d(ctx, ggml_repeat_4d(ctx, y, dim, hv / hk, hk, batch), dim, hv, batch);
    };
    q = unit(q);
    k = unit(k);
    auto * beta = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w.beta, x));
    beta = ggml_reshape_3d(ctx, beta, 1, hv, batch);
    auto * alpha = ggml_softplus(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w.alpha, x), w.dt));
    auto * decay = ggml_reshape_3d(ctx, ggml_mul(ctx, alpha, w.a), 1, hv, batch);
    auto * combined = ggml_gated_delta_net(ctx, q, k, v, decay, beta, state.recurrence, 1);
    const auto d = ggml_row_size(combined->type, dim);
    const auto out_stride = ggml_row_size(combined->type, inner);
    auto * next = ggml_view_3d(ctx, combined, dim, dim, hv, d, d * dim, out_stride * batch);
    ggml_build_forward_expand(graph, ggml_cpy(ctx, next, state.recurrence));
    auto * out = ggml_view_3d(ctx, combined, dim, hv, batch, d, out_stride, 0);
    out = ggml_mul(ctx, ggml_rms_norm(ctx, out, g.rms_norm_epsilon), w.norm);
    auto * z = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w.z, x), dim, hv, batch);
    out = ggml_scale(ctx, ggml_mul(ctx, out, ggml_sigmoid(ctx, z)), 2.0f);
    return ggml_mul_mat(ctx, w.out, ggml_reshape_2d(ctx, out, inner, batch));
}

} // namespace

ggml_tensor * build_trunk(ggml_context * ctx, ggml_cgraph * graph, const Geometry & g,
    std::span<const Layer> layers, const TrunkWeights & weights, std::span<const BlockState> state,
    ggml_tensor * tokens, ggml_tensor * positions, int64_t start, ggml_tensor * mask, ggml_tensor * out_row,
    bool want_logits, ExpertBank * expert_bank, ggml_backend_sched * sched) {
    auto * x = ggml_get_rows(ctx, weights.embedding, tokens);
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & l = layers[i];
        const auto & w = weights.blocks[i];
        auto * input = gated_norm(ctx, x, w.attn_norm, g.rms_norm_epsilon);
        ggml_build_forward_expand(graph, input);
        ggml_tensor * attn;
        if (l.recurrent) {
            attn = recurrent(ctx, graph, input, g, w.gdn, state[i]);
        } else {
            const MlaConfig config{
                .n_embd = g.embedding_length, .n_head = l.heads,
                .n_q_lora = g.q_lora_rank, .n_kv_lora = g.kv_lora_rank,
                .n_qk_nope = g.mla_key_length - g.rope_dimensions, .n_rot = static_cast<int>(g.rope_dimensions),
                .n_v = g.mla_value_length,
                .indexer_n_head = g.indexer_head_count, .indexer_head_size = g.indexer_key_length,
                .indexer_top_k = static_cast<int>(g.indexer_top_k), .rms_eps = g.rms_norm_epsilon,
                .rope_ctx_orig = static_cast<int32_t>(g.rope_original_context_length),
                .rope_freq_base = g.rope_freq_base, .rope_freq_scale = g.rope_freq_scale,
                .yarn_ext_factor = g.rope_ext_factor, .yarn_attn_factor = g.rope_attn_factor,
                .yarn_beta_fast = g.rope_yarn_beta_fast, .yarn_beta_slow = g.rope_yarn_beta_slow,
                .rope_yarn_log_mul = g.rope_yarn_log_mul,
            };
            attn = build_mla(ctx, graph, config, w.mla, state[i].mla, input, positions, start, mask);
        }
        if (!want_logits && i + 1 == layers.size()) {
            // No later layer consumes this output; only its recurrent/MLA writes are needed.
            return nullptr;
        }
        if (out_row && i + 1 == layers.size()) {
            // State writes for the entire batch have already been attached to the graph.
            attn = ggml_get_rows(ctx, attn, out_row);
            x = ggml_get_rows(ctx, x, out_row);
        }
        x = ggml_add(ctx, x, gated_norm(ctx, attn, w.attn_post, g.rms_norm_epsilon));
        input = gated_norm(ctx, x, w.ffn_norm, g.rms_norm_epsilon);
        auto * ff = dense_ffn(ctx, input, w.dense, l.swiglu_clamp_shexp);
        if (!l.dense) {
            ff = ggml_add(ctx, routed_ffn(ctx, graph, input, g, l, w.routed, expert_bank, sched, i), ff);
        }
        x = ggml_add(ctx, x, gated_norm(ctx, ff, w.ffn_post, g.rms_norm_epsilon));
    }
    x = ggml_mul_mat(ctx, weights.output, gated_norm(ctx, x, weights.output_norm, g.rms_norm_epsilon));
    if (g.final_logit_softcapping > 0.0f) {
        const float cap = g.final_logit_softcapping;
        x = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f / cap)), cap);
    }
    ggml_set_output(x);
    ggml_build_forward_expand(graph, x);
    return x;
}

} // namespace strata::gigachat4
