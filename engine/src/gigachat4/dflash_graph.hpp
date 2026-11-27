#pragma once

#include "mla.hpp"

#include <array>
#include <cstdint>

namespace strata::gigachat4 {

struct DflashWeights;
struct Geometry;

// Appends projected target features to the five draft KV caches, without running
// draft blocks. Taps are contiguous [12800, rows], in checkpoint layer order.
void build_dflash_observe(ggml_context * ctx, ggml_cgraph * graph, const Geometry & geometry,
                         const DflashWeights & weights, const std::array<MlaState, 5> & states,
                         ggml_tensor * taps, ggml_tensor * positions);

// Runs one [2560, 8] anchor/mask embedding block. Positions are physical cache
// rows and the noncausal mask exposes the committed prefix and all eight slots.
// The caller attaches the selector to the returned [2560, 8] hidden states.
ggml_tensor * build_dflash_block(ggml_context * ctx, ggml_cgraph * graph, const Geometry & geometry,
                                const DflashWeights & weights, const std::array<MlaState, 5> & states,
                                ggml_tensor * embeddings, ggml_tensor * positions, std::int64_t start,
                                ggml_tensor * noncausal_mask);

} // namespace strata::gigachat4
