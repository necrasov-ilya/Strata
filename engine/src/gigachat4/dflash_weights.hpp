#pragma once

#include "trunk.hpp"

#include "ggml-backend.h"

#include <array>
#include <cstddef>
#include <memory>
#include <string>

namespace strata::gigachat4 {

struct DflashConvWeights {
    ggml_tensor * base;       // F32 [channel, tap, input/output side]
    ggml_tensor * projection; // BF16 [channel, group * tap * side count]
};

struct DflashLayerWeights {
    GatedNormWeights input_norm, attention_post, ffn_norm, ffn_post;
    MlaWeights mla;
    FeedForwardWeights ffn;
    DflashConvWeights attention_conv, ffn_conv;
};

struct DflashWeights {
    std::array<DflashLayerWeights, 5> layers;
    ggml_tensor * projection;
    GatedNormWeights input_norm, output_norm;
    ggml_tensor * selector_proj, * predecessor, * successor;
};

class DflashModel {
public:
    // The official BF16 file stays unchanged; compact mode converts large
    // draft projections on load. The GPU backend must outlive the model.
    DflashModel(const std::string & path, const Geometry & geometry, ggml_backend_t gpu, bool compact);
    ~DflashModel();
    DflashModel(const DflashModel &) = delete;
    DflashModel & operator=(const DflashModel &) = delete;

    const DflashWeights & weights() const { return weights_; }
    std::size_t bytes() const;

private:
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{nullptr, ggml_backend_buffer_free};
    DflashWeights weights_{};
};

} // namespace strata::gigachat4
