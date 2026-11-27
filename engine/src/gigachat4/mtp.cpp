// GigaChat4 NextN arithmetic follows llama.cpp's MIT-licensed implementation at
// 0541e50e2fd463b376a3332fd891243aa5ce9c6a (src/models/gigachat4.cpp).
#include "mtp.hpp"

#include "ggml.h"

#include <stdexcept>
#include <string>

namespace strata::gigachat4 {

MtpWeights bind_mtp_weights(const Geometry & g, const Layer & layer, const TrunkWeights & trunk,
    const std::unordered_map<std::string_view, ggml_tensor *> & named) {
    std::string name = "blk." + std::to_string(g.trunk_layers) + '.';
    const auto prefix_size = name.size();
    name.reserve(GGML_MAX_NAME);
    auto get = [&](std::string_view stem, std::string_view suffix = ".weight", bool optional = false) -> ggml_tensor * {
        name.resize(prefix_size);
        name.append(stem).append(suffix);
        if (const auto it = named.find(name); it != named.end()) return it->second;
        if (!optional) throw std::runtime_error("missing NextN tensor '" + name + "'");
        return nullptr;
    };
    auto norm = [&](std::string_view stem, bool optional = false) -> GatedNormWeights {
        return {get(stem, ".weight", optional), get(stem, "_gate_up.weight", optional),
                get(stem, "_gate_down.weight", optional)};
    };

    auto * embedding = get("nextn.embed_tokens", ".weight", true);
    auto * output = get("nextn.shared_head_head", ".weight", true);
    const auto output_norm = norm("nextn.shared_head_norm", true);
    if (bool(output_norm.weight) != bool(output_norm.up) || bool(output_norm.weight) != bool(output_norm.down)) {
        throw std::runtime_error("incomplete NextN shared head norm in block " + std::to_string(g.trunk_layers));
    }

    MtpWeights w{
        .embedding = embedding ? embedding : trunk.embedding,
        .embedding_norm = norm("nextn.enorm"),
        .hidden_norm = norm("nextn.hnorm"),
        .projection = get("nextn.eh_proj"),
        .attn_norm = norm("attn_norm"),
        .attn_post = norm("post_attention_norm"),
        .ffn_norm = norm("ffn_norm"),
        .ffn_post = norm("post_ffw_norm"),
        .mla = {
            .wq_a = get("attn_q_a"),
            .attn_q_a_norm = get("attn_q_a_norm"),
            .attn_q_a_norm_gate_up = get("attn_q_a_norm_gate_up"),
            .attn_q_a_norm_gate_down = get("attn_q_a_norm_gate_down"),
            .wq_b = get("attn_q_b"),
            .wkv_a_mqa = get("attn_kv_a_mqa"),
            .attn_kv_a_norm = get("attn_kv_a_norm"),
            .attn_kv_a_norm_gate_up = get("attn_kv_a_norm_gate_up"),
            .attn_kv_a_norm_gate_down = get("attn_kv_a_norm_gate_down"),
            .wk_b = get("attn_k_b"),
            .wv_b = get("attn_v_b"),
            .wqkv_gate = get("attn_gate"),
            .wo = get("attn_output"),
        },
        .dense = {get("ffn_up"), get("ffn_gate"), get("ffn_down")},
        .output_norm = output_norm.weight ? output_norm : trunk.output_norm,
        .output = output ? output : trunk.output,
    };
    if (layer.indexer) {
        w.mla.indexer_attn_q_b = get("indexer.attn_q_b");
        w.mla.indexer_attn_k = get("indexer.attn_k");
        w.mla.indexer_k_norm = get("indexer.k_norm");
        w.mla.indexer_proj = get("indexer.proj");
    }
    return w;
}

MtpResult build_mtp(ggml_context * ctx, ggml_cgraph * graph, const Geometry & g, const Layer & layer,
    const MtpWeights & w, const MlaState & state, ggml_tensor * tokens, ggml_tensor * previous_hidden,
    ggml_tensor * positions, std::int64_t start, ggml_tensor * mask, ggml_tensor * out_row) {
    const float eps = g.rms_norm_epsilon;
    auto * emb = build_gated_norm(ctx, ggml_get_rows(ctx, w.embedding, tokens), w.embedding_norm, eps);
    auto * prev = build_gated_norm(ctx, previous_hidden, w.hidden_norm, eps);
    auto * x = ggml_mul_mat(ctx, w.projection, ggml_concat(ctx, emb, prev, 0));
    auto * attn = build_mla(ctx, graph, make_mla_config(g, layer), w.mla, state,
        build_gated_norm(ctx, x, w.attn_norm, eps), positions, start, mask);
    // MLA has attached its writes; no other NextN nodes are needed to prime the cache.
    if (!out_row) return {};

    x = ggml_add(ctx, x, build_gated_norm(ctx, attn, w.attn_post, eps));
    auto * ff = build_dense_ffn(ctx, build_gated_norm(ctx, x, w.ffn_norm, eps), w.dense, layer.swiglu_clamp_shexp);
    x = ggml_add(ctx, x, build_gated_norm(ctx, ff, w.ffn_post, eps));
    auto * hidden = build_gated_norm(ctx, x, w.output_norm, eps);
    auto * logits = build_lm_head(ctx, ggml_get_rows(ctx, hidden, out_row), w.output, g.final_logit_softcapping);
    ggml_set_output(hidden);
    ggml_set_output(logits);
    ggml_build_forward_expand(graph, logits);
    return {hidden, logits};
}

} // namespace strata::gigachat4
