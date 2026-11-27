#pragma once

#include "trunk.hpp"

#include <cstdint>
#include <string_view>
#include <unordered_map>

namespace strata::gigachat4 {

struct MtpWeights {
    ggml_tensor * embedding;
    GatedNormWeights embedding_norm, hidden_norm;
    ggml_tensor * projection;
    GatedNormWeights attn_norm, attn_post, ffn_norm, ffn_post;
    MlaWeights mla;
    FeedForwardWeights dense;
    GatedNormWeights output_norm;
    ggml_tensor * output;
};

struct MtpResult {
    ggml_tensor * hidden = nullptr;
    ggml_tensor * logits = nullptr;
};

MtpWeights bind_mtp_weights(const Geometry & g, const Layer & layer, const TrunkWeights & trunk,
    const std::unordered_map<std::string_view, ggml_tensor *> & named);

// One prior hidden row per token, in the order of the cache append. Positions,
// mask and cache follow build_mla's contract. A null out_row appends cache only;
// otherwise keep all normalized hidden rows and emit logits for the I32 row IDs.
MtpResult build_mtp(ggml_context * ctx, ggml_cgraph * graph, const Geometry & g, const Layer & layer,
    const MtpWeights & weights, const MlaState & state, ggml_tensor * tokens, ggml_tensor * previous_hidden,
    ggml_tensor * positions, std::int64_t start, ggml_tensor * mask, ggml_tensor * out_row);

} // namespace strata::gigachat4
