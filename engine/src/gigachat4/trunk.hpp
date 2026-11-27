#pragma once

#include "mla.hpp"
#include "strata/gigachat4/model.hpp"

#include <span>

struct ggml_backend_sched;

namespace strata::gigachat4 {

class ExpertBank;

struct GatedNormWeights {
    ggml_tensor * weight;
    ggml_tensor * up;
    ggml_tensor * down;
};

struct GdnWeights {
    ggml_tensor * qkv;
    ggml_tensor * z;
    ggml_tensor * beta;
    ggml_tensor * alpha;
    ggml_tensor * dt;
    ggml_tensor * a;
    ggml_tensor * conv;
    ggml_tensor * norm;
    ggml_tensor * out;
};

struct FeedForwardWeights {
    ggml_tensor * up;
    ggml_tensor * gate;
    ggml_tensor * down;
};

struct RoutedWeights {
    FeedForwardWeights experts;
    ggml_tensor * router;
    ggml_tensor * correction;
};

struct BlockWeights {
    GatedNormWeights attn_norm, attn_post, ffn_norm, ffn_post;
    GdnWeights gdn;
    MlaWeights mla;
    FeedForwardWeights dense;
    RoutedWeights routed;
};

struct BlockState {
    MlaState mla;
    ggml_tensor * conv;
    ggml_tensor * recurrence;
};

struct TrunkWeights {
    ggml_tensor * embedding;
    GatedNormWeights output_norm;
    ggml_tensor * output;
    std::span<const BlockWeights> blocks;
};

// Positions and mask are built by the caller for one causal stream. out_row is
// a one-element I32 input to emit one row. A state-only batch returns null.
ggml_tensor * build_trunk(ggml_context * ctx, ggml_cgraph * graph, const Geometry & geometry,
    std::span<const Layer> layers, const TrunkWeights & weights, std::span<const BlockState> state,
    ggml_tensor * tokens, ggml_tensor * positions, int64_t start, ggml_tensor * mask, ggml_tensor * out_row,
    bool want_logits, ExpertBank * expert_bank, ggml_backend_sched * sched);

} // namespace strata::gigachat4
