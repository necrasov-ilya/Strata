#pragma once

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

namespace strata::gigachat4 {

struct DflashWeights;

// Appends the device-side greedy selector. Hidden is [2560, 8], anchor is one
// I32 token, and the graph output is the seven proposed I32 IDs (no anchor).
ggml_tensor * build_dflash_selector(ggml_context * ctx, ggml_cgraph * graph, const DflashWeights & weights,
                                   ggml_tensor * target_head, float target_softcap,
                                   ggml_tensor * hidden, ggml_tensor * anchor);

} // namespace strata::gigachat4
