#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <iosfwd>
#include <memory>
#include <span>

namespace strata::gigachat4 {

struct BlockWeights;
struct FeedForwardWeights;
struct Layer;

// Single-stream decode cache. The GPU and mapped weights must outlive the bank;
// the attached scheduler and graphs using the bank must finish and be freed first.
class ExpertBank {
public:
    ExpertBank(ggml_backend_t gpu, std::span<const BlockWeights> blocks, std::span<const Layer> layers,
               unsigned expert_count, size_t budget_bytes);
    ~ExpertBank();
    ExpertBank(const ExpertBank &) = delete;
    ExpertBank & operator=(const ExpertBank &) = delete;

    void attach(ggml_backend_sched_t sched);

    // Call after expanding the router and mixture weights. Only the local
    // matmul weights and indices change; the mixture still uses the original IDs.
    ggml_tensor * remap(ggml_context * ctx, ggml_cgraph * graph, ggml_backend_sched_t sched,
                         size_t il, FeedForwardWeights & experts, ggml_tensor * selected);

    size_t bytes() const;
    void log(std::ostream & out) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata::gigachat4
