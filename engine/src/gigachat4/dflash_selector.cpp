// DFlash2 candidate selection follows SGLang ff142897935ec6ede004dea8439d6111110bd446
// (models/dflash.py and speculative/dflash_worker_v2.py).
#include "dflash_selector.hpp"

#include "dflash_weights.hpp"

#include "ggml.h"

namespace strata::gigachat4 {
namespace {

constexpr int hidden_size = 2560;
constexpr int slots = 7;
constexpr int top_k = 16;
constexpr int rank = 256;

// GGML matmul and top-k use F32 results; keep the reference's reduced-precision
// result boundary without allocating a second F32 buffer.
ggml_tensor * round_logits(ggml_context * ctx, ggml_tensor * x, ggml_type type) {
    return ggml_cpy(ctx, ggml_cast(ctx, x, type), x);
}

// View flattened slot rows as [width, rows_per_slot, count].
ggml_tensor * slot_view(ggml_context * ctx, ggml_tensor * x, int rows_per_slot, int first, int count) {
    const auto stride = rows_per_slot * x->nb[1];
    return ggml_view_3d(ctx, x, x->ne[0], rows_per_slot, count, x->nb[1], stride, first * stride);
}

// Return the winning candidate index for each [predecessor, slot] row.
ggml_tensor * edge_winners(ggml_context * ctx, ggml_tensor * pred, ggml_tensor * succ,
                           ggml_tensor * projected, ggml_tensor * unary, ggml_tensor * ids,
                           float vocab_size) {
    // Score[c,p,s] = unary[c,s] + dot(B[c], A[p] * project(hidden[s])).
    // The reference rounds the elementwise product and the dot to BF16, then
    // adds the FP32 unary score. GGML gathers widen BF16 values losslessly.
    auto * product = ggml_cast(ctx, ggml_mul_inplace(ctx, pred, projected), GGML_TYPE_BF16);
    auto * pair = round_logits(ctx, ggml_mul_mat(ctx, succ, product), GGML_TYPE_BF16);
    auto * scores = ggml_add_inplace(ctx, pair, unary);

    // CUDA argmax does not guarantee the first index on ties, and radix top-k
    // need not order the returned IDs. Among equal maxima prefer the lowest
    // token ID, without perturbing or reordering unequal scores.
    auto * max = ggml_pool_1d(ctx, scores, GGML_OP_POOL_MAX, top_k, top_k, 0);
    auto * key = ggml_sub_inplace(ctx, scores, max);
    key = ggml_sgn_inplace(ctx, key);
    key = ggml_scale_inplace(ctx, key, vocab_size);
    key = ggml_sub_inplace(ctx, key, ids);
    return ggml_argmax(ctx, ggml_reshape_2d(ctx, key, top_k, ggml_nrows(key)));
}

} // namespace

ggml_tensor * build_dflash_selector(ggml_context * ctx, ggml_cgraph * graph, const DflashWeights & weights,
                                   ggml_tensor * target_head, float target_softcap,
                                   ggml_tensor * hidden, ggml_tensor * anchor) {
    const auto vocab_size = target_head->ne[1];
    GGML_ASSERT(vocab_size >= top_k && vocab_size <= (1 << 23)); // float tie keys must be exact
    GGML_ASSERT(ggml_is_matrix(hidden) && hidden->ne[0] == hidden_size && hidden->ne[1] == slots + 1);
    GGML_ASSERT(anchor->type == GGML_TYPE_I32 && ggml_nelements(anchor) == 1);
    GGML_ASSERT(ggml_is_matrix(target_head) && target_head->ne[0] == hidden_size);
    GGML_ASSERT(weights.selector_proj->type == GGML_TYPE_BF16 && weights.selector_proj->ne[0] == hidden_size &&
                weights.selector_proj->ne[1] == rank && ggml_is_matrix(weights.selector_proj));
    GGML_ASSERT(weights.predecessor->type == GGML_TYPE_BF16 && weights.predecessor->ne[0] == rank &&
                weights.predecessor->ne[1] == vocab_size && ggml_is_matrix(weights.predecessor));
    GGML_ASSERT(weights.successor->type == GGML_TYPE_BF16 && ggml_are_same_shape(weights.predecessor, weights.successor));

    // shift_label=true: row i proposes token i+1, so also score the anchor's hidden row.
    auto * draft = ggml_view_2d(ctx, hidden, hidden_size, slots, hidden->nb[1], 0);
    if (draft->type != GGML_TYPE_BF16) draft = ggml_cast(ctx, draft, GGML_TYPE_BF16);
    const auto head_type = target_head->type;
    const bool reduced_head = head_type == GGML_TYPE_BF16 || head_type == GGML_TYPE_F16;
    // Quantized heads retain their native GGML matmul path, which expects F32 activations.
    auto * head_input = head_type == GGML_TYPE_BF16 ? draft :
        ggml_cast(ctx, draft, reduced_head ? head_type : GGML_TYPE_F32);
    auto * logits = ggml_mul_mat(ctx, target_head, head_input);
    if (reduced_head) logits = round_logits(ctx, logits, head_type);
    auto * candidates = ggml_top_k(ctx, logits, top_k);
    auto * logits_by_slot = ggml_reshape_3d(ctx, logits, 1, vocab_size, slots);
    auto * unary = ggml_reshape_2d(ctx, ggml_get_rows(ctx, logits_by_slot, candidates), top_k, slots);
    // Softcapping is monotone. Apply it only to the gathered unary logits, as
    // in SGLang, avoiding vocabulary-sized transforms and saturated cutoff ties.
    if (target_softcap > 0.0f) {
        unary = ggml_scale_inplace(ctx, unary, 1.0f / target_softcap);
        unary = ggml_tanh_inplace(ctx, unary);
        unary = ggml_scale_inplace(ctx, unary, target_softcap);
    }

    auto * projected = round_logits(ctx, ggml_mul_mat(ctx, weights.selector_proj, draft), GGML_TYPE_BF16);
    auto * all_candidates = ggml_reshape_1d(ctx, candidates, top_k * slots);
    auto * succ = ggml_cast(ctx, ggml_get_rows(ctx, weights.successor, all_candidates), GGML_TYPE_BF16);
    auto * ids_f32 = ggml_cast(ctx, candidates, GGML_TYPE_F32);
    const auto vocab_f32 = static_cast<float>(vocab_size);

    // Compute the transition maps in parallel so the dependent part of the
    // greedy walk is just one I32 lookup per slot. Slot zero has one real edge
    // row (from the anchor); later slots have one row per previous candidate.
    auto * first = edge_winners(ctx, ggml_get_rows(ctx, weights.predecessor, anchor),
        slot_view(ctx, succ, top_k, 0, 1), slot_view(ctx, projected, 1, 0, 1),
        slot_view(ctx, unary, 1, 0, 1), slot_view(ctx, ids_f32, 1, 0, 1), vocab_f32);
    auto * prev_ids = ggml_view_1d(ctx, all_candidates, top_k * (slots - 1), 0);
    auto * prev_rows = ggml_get_rows(ctx, weights.predecessor, prev_ids);
    auto * tail = edge_winners(ctx, ggml_reshape_3d(ctx, prev_rows, rank, top_k, slots - 1),
        slot_view(ctx, succ, top_k, 1, slots - 1), slot_view(ctx, projected, 1, 1, slots - 1),
        slot_view(ctx, unary, 1, 1, slots - 1), slot_view(ctx, ids_f32, 1, 1, slots - 1), vocab_f32);

    // Each index selects a candidate from its own slot, not a vocabulary ID.
    // Store the indices once, then do a single batched lookup of the final IDs.
    ggml_tensor * indices = nullptr;
    auto * winner = first;
    for (int slot = 0; slot < slots; ++slot) {
        if (slot != 0) {
            auto * map = ggml_view_2d(ctx, tail, 1, top_k, tail->nb[0], (slot - 1) * top_k * tail->nb[0]);
            winner = ggml_get_rows(ctx, map, winner);
        }
        indices = indices ? ggml_concat(ctx, indices, winner, 1) : winner;
    }
    auto * ids_by_slot = ggml_reshape_3d(ctx, candidates, 1, top_k, slots);
    auto * result = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ids_by_slot, indices), slots);
    ggml_set_name(result, "dflash.proposals");
    ggml_set_output(result);
    ggml_build_forward_expand(graph, result);
    return result;
}

} // namespace strata::gigachat4
