#include "dflash_graph.hpp"

#include "dflash_weights.hpp"
#include "trunk.hpp"

#include "ggml.h"

namespace strata::gigachat4 {
namespace {

constexpr std::int64_t hidden_size = 2560;
constexpr std::int64_t block_size = 8;
constexpr std::int64_t group_size = 16;
constexpr std::int64_t groups = hidden_size / group_size;
constexpr std::int64_t taps_per_side = 2;
constexpr std::int64_t kernel_rows = 2 * taps_per_side;

MlaConfig draft_mla_config(const Geometry & geometry) {
    // The official draft shares the target's MLA dimensions and YaRN parameters,
    // but every draft layer is 32-head MLA without an indexer.
    return make_mla_config(geometry, Layer{.heads = 32});
}

ggml_tensor * conv_kernel(ggml_context * ctx, ggml_tensor * input, const DflashConvWeights & weights) {
    // Projection rows are ordered [side, tap, group] in the checkpoint. Match
    // each delta with its 16 channels, then add the base [side, tap, channel].
    auto * delta = ggml_mul_mat(ctx, weights.projection, input);
    delta = ggml_reshape_4d(ctx, delta, 1, groups, kernel_rows, block_size);
    delta = ggml_repeat_4d(ctx, delta, group_size, groups, kernel_rows, block_size);
    auto * base = ggml_reshape_3d(ctx, weights.base, group_size, groups, kernel_rows);
    return ggml_add(ctx, delta, base);
}

ggml_tensor * convolve(ggml_context * ctx, ggml_tensor * x, ggml_tensor * kernel, std::int64_t side) {
    const auto offset = side * taps_per_side * kernel->nb[2];
    auto * k0 = ggml_view_2d(ctx, kernel, hidden_size, block_size, kernel->nb[3], offset);
    auto * k1 = ggml_view_2d(ctx, kernel, hidden_size, block_size - 1, kernel->nb[3],
                             offset + kernel->nb[2] + kernel->nb[3]);
    auto * previous = ggml_view_2d(ctx, x, hidden_size, block_size - 1, x->nb[1], 0);
    auto * current_tap = ggml_mul(ctx, x, k0);
    auto * previous_tap = ggml_mul(ctx, previous, k1);
    // Tap 1 uses the destination slot's coefficient, but the preceding slot's
    // activation. Slot 0 has no preceding slot in this block, even with a prefix.
    return ggml_acc(ctx, current_tap, previous_tap, current_tap->nb[1], current_tap->nb[2],
                    current_tap->nb[3], current_tap->nb[1]);
}

} // namespace

void build_dflash_observe(ggml_context * ctx, ggml_cgraph * graph, const Geometry & geometry,
                         const DflashWeights & weights, const std::array<MlaState, 5> & states,
                         ggml_tensor * taps, ggml_tensor * positions) {
    GGML_ASSERT(geometry.embedding_length == hidden_size && taps->ne[0] == 5 * hidden_size &&
                ggml_is_matrix(taps) && ggml_is_contiguous(taps));
    const auto config = draft_mla_config(geometry);
    // context_input_norm = "none": all five MLA projections consume the same
    // hidden_norm(fc(taps)), without layer-specific pre-norm or convolution.
    auto * hidden = build_gated_norm(ctx, ggml_mul_mat(ctx, weights.projection, taps),
                                    weights.input_norm, config.rms_eps);
    for (std::size_t i = 0; i < states.size(); ++i) {
        append_mla_context(ctx, graph, config, weights.layers[i].mla, states[i], hidden, positions);
    }
}

ggml_tensor * build_dflash_block(ggml_context * ctx, ggml_cgraph * graph, const Geometry & geometry,
                                const DflashWeights & weights, const std::array<MlaState, 5> & states,
                                ggml_tensor * embeddings, ggml_tensor * positions, std::int64_t start,
                                ggml_tensor * noncausal_mask) {
    GGML_ASSERT(geometry.embedding_length == hidden_size && embeddings->ne[0] == hidden_size &&
                embeddings->ne[1] == block_size && ggml_is_matrix(embeddings));
    const auto config = draft_mla_config(geometry);
    auto * x = embeddings;
    for (std::size_t i = 0; i < states.size(); ++i) {
        const auto & w = weights.layers[i];
        auto * input = build_gated_norm(ctx, x, w.input_norm, config.rms_eps);
        auto * kernel = conv_kernel(ctx, input, w.attention_conv);
        auto * attn = build_mla(ctx, graph, config, w.mla, states[i], convolve(ctx, input, kernel, 0),
                                positions, start, noncausal_mask);
        attn = convolve(ctx, attn, kernel, 1);
        x = ggml_add(ctx, x, build_gated_norm(ctx, attn, w.attention_post, config.rms_eps));

        input = build_gated_norm(ctx, x, w.ffn_norm, config.rms_eps);
        kernel = conv_kernel(ctx, input, w.ffn_conv);
        auto * ff = build_dense_ffn(ctx, convolve(ctx, input, kernel, 0), w.ffn, 10.0f);
        ff = convolve(ctx, ff, kernel, 1);
        x = ggml_add(ctx, x, build_gated_norm(ctx, ff, w.ffn_post, config.rms_eps));
    }
    return build_gated_norm(ctx, x, weights.output_norm, config.rms_eps);
}

} // namespace strata::gigachat4
