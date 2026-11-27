#include "expert_bank.hpp"

#include "trunk.hpp"

#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <unordered_map>
#include <vector>

namespace strata::gigachat4 {
namespace {

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

constexpr std::array parts{&FeedForwardWeights::up, &FeedForwardWeights::gate, &FeedForwardWeights::down};
constexpr int32_t empty = -1;

Context tensor_context(size_t tensors) {
    Context ctx(ggml_init({(tensors + 1) * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!ctx) throw std::runtime_error("could not create expert cache tensor context");
    return ctx;
}

size_t slab_bytes(ggml_backend_buffer_type_t buft, const FeedForwardWeights & weights, unsigned slots) {
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    size_t total = 0;
    for (auto part : parts) {
        ggml_tensor shape = *(weights.*part);
        // CUDA MMQ may read past the last usable expert. The extra slot is
        // physical padding, not addressable by the slot map or matmul shape.
        shape.ne[2] = int64_t(slots) + 1;
        shape.nb[3] = shape.nb[2] * shape.ne[2];
        total += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, &shape), alignment);
    }
    return total;
}

struct LayerCache {
    struct Slot {
        int32_t expert;
        int32_t prev;
        int32_t next;
    };

    FeedForwardWeights source{};
    FeedForwardWeights banks{};
    ggml_tensor * map = nullptr;
    std::vector<Slot> slots;
    int32_t oldest = 0;
    int32_t newest = 0;

    void init_lru(int32_t count) {
        slots.resize(count);
        newest = count - 1;
        for (int32_t i = 0; i < count; ++i) {
            slots[i] = {empty, i - 1, i < newest ? i + 1 : empty};
        }
    }

    void touch(int32_t i) {
        if (i == newest) return;
        auto & slot = slots[i];
        if (slot.prev == empty) oldest = slot.next;
        else slots[slot.prev].next = slot.next;
        slots[slot.next].prev = slot.prev;
        slots[newest].next = i;
        slot.prev = newest;
        slot.next = empty;
        newest = i;
    }
};

} // namespace

struct ExpertBank::Impl {
    struct Fill {
        int32_t expert;
        int32_t slot;
    };

    Impl(ggml_backend_t device, size_t layer_count, size_t active_layers, size_t max_used)
        : gpu(device), gpu_ctx(tensor_context(active_layers * parts.size() * 2)),
          host_ctx(tensor_context(active_layers)), layers(layer_count), ids(max_used), fills(max_used) {
        layer_of.reserve(active_layers);
    }

    static bool copy_weight(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst,
                            ggml_cgraph * graph, void * user) {
        auto & self = *static_cast<Impl *>(user);
        const auto it = self.layer_of.find(src);
        if (it == self.layer_of.end()) return false;
        GGML_ASSERT(backend == self.gpu);
        self.fill_and_copy(self.layers[it->second], dst, graph);
        return true;
    }

    void fill_and_copy(LayerCache & layer, ggml_tensor * dst, ggml_cgraph * graph) {
        const std::span nodes(ggml_graph_nodes(graph), size_t(ggml_graph_n_nodes(graph)));
        const auto lookup = std::find_if(nodes.begin(), nodes.end(), [dst](const ggml_tensor * node) {
            return node->op == GGML_OP_GET_ROWS && node->src[0] == dst;
        });
        GGML_ASSERT(lookup != nodes.end());
        const auto * selected = (*lookup)->src[1];
        const auto * base = selected->view_src ? selected->view_src : selected;
        // The host weight makes GET_ROWS start a split. Reading IDs from a
        // producer in that same split would read stale, or uninitialized, data.
        GGML_ASSERT(std::find(nodes.begin(), nodes.end(), base) == nodes.end());
        GGML_ASSERT(selected->type == GGML_TYPE_I32 && ggml_is_contiguous(selected));
        const size_t n = ggml_nelements(selected);
        GGML_ASSERT(n <= ids.size() && n <= layer.slots.size());
        const size_t id_bytes = n * sizeof(ids[0]);
        ggml_backend_tensor_get_async(gpu, selected, ids.data(), 0, id_bytes);
        // Also completes any previous read of the host map before rewriting it.
        ggml_backend_synchronize(gpu);

        auto * map = static_cast<int32_t *>(layer.map->data);
        const auto routed = std::span(ids.data(), n);
        // Move every hit away from the eviction end before filling any miss.
        // With at least n slots, neither those hits nor new fills can be evicted.
        for (const int32_t expert : routed) {
            GGML_ASSERT(expert >= 0 && expert < layer.map->ne[1]);
            const int32_t slot = map[expert];
            if (slot != empty) {
                layer.touch(slot);
                ++hits;
            }
        }
        size_t n_fills = 0;
        for (const int32_t expert : routed) {
            if (map[expert] != empty) continue;
            const int32_t slot = layer.oldest;
            auto & entry = layer.slots[slot];
            if (entry.expert != empty) map[entry.expert] = empty;
            entry.expert = expert;
            map[expert] = slot;
            layer.touch(slot);
            fills[n_fills++] = {expert, slot};
        }
        misses += n_fills;

        for (size_t i = 0; i < n_fills;) {
            const auto [expert, slot] = fills[i];
            size_t run = 1;
            while (i + run < n_fills && fills[i + run].expert == expert + int64_t(run) &&
                   fills[i + run].slot == slot + int64_t(run)) {
                ++run;
            }
            for (auto part : parts) {
                const auto * original = layer.source.*part;
                const size_t stride = original->nb[2];
                const auto * data = static_cast<const uint8_t *>(original->data) + expert * stride;
                ggml_backend_tensor_set_async(gpu, layer.banks.*part, data, slot * stride, run * stride);
                uploaded += run * stride;
            }
            i += run;
        }
        // Scheduler scratch can be reused by other splits. Its slot map must
        // be sent each time, even when all expert payloads are already resident.
        ggml_backend_tensor_set_async(gpu, dst, map, 0, ggml_nbytes(layer.map));
    }

    ggml_backend_t gpu;
    ggml_backend_sched_t sched = nullptr;
    Context gpu_ctx, host_ctx;
    Buffer gpu_buffer{nullptr, ggml_backend_buffer_free};
    Buffer host_buffer{nullptr, ggml_backend_buffer_free};
    std::vector<LayerCache> layers;
    std::unordered_map<const ggml_tensor *, size_t> layer_of;
    std::vector<int32_t> ids;
    std::vector<Fill> fills;
    size_t slots = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t uploaded = 0;
};

ExpertBank::ExpertBank(ggml_backend_t gpu, std::span<const BlockWeights> blocks, std::span<const Layer> layers,
                       unsigned expert_count, size_t budget_bytes) {
    if (!budget_bytes) return;
    GGML_ASSERT(blocks.size() == layers.size() && expert_count <= unsigned(std::numeric_limits<int32_t>::max()));
    const auto buft = ggml_backend_get_default_buffer_type(gpu);
    const auto host_buft = ggml_backend_cpu_buffer_type();
    // A backend that can directly read the host map would bypass the callback.
    if (ggml_backend_supports_buft(gpu, host_buft)) return;

    struct Plan {
        unsigned slots = 0;
        size_t bytes = 0;
    };
    std::vector<Plan> plans(blocks.size());
    size_t active_layers = 0, max_used = 0;
    size_t remaining = budget_bytes;
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto used = layers[i].experts_used;
        if (layers[i].dense || !used || used > expert_count) continue;
        const auto & weights = blocks[i].routed.experts;
        const bool all_host = std::all_of(parts.begin(), parts.end(), [&](auto part) {
            const auto * w = weights.*part;
            return w && w->buffer && w->data && ggml_backend_buffer_is_host(w->buffer) &&
                   w->ne[2] == expert_count && w->ne[3] == 1 && ggml_is_contiguous(w);
        });
        if (!all_host) continue;
        const size_t needed = slab_bytes(buft, weights, used);
        if (needed > remaining) continue;
        plans[i] = {used, needed};
        remaining -= needed;
        ++active_layers;
        max_used = std::max(max_used, size_t(used));
    }
    if (!active_layers) return;

    // Fund a viable minimum in layer order, then give each active layer one
    // extra slot per pass as long as it fits in the remaining budget.
    for (bool grew = true; grew;) {
        grew = false;
        for (size_t i = 0; i < plans.size(); ++i) {
            auto & plan = plans[i];
            if (!plan.slots || plan.slots == expert_count) continue;
            const size_t next = slab_bytes(buft, blocks[i].routed.experts, plan.slots + 1);
            if (next - plan.bytes > remaining) continue;
            remaining -= next - plan.bytes;
            plan = {plan.slots + 1, next};
            grew = true;
        }
    }

    auto impl = std::make_unique<Impl>(gpu, blocks.size(), active_layers, max_used);
    for (size_t i = 0; i < plans.size(); ++i) {
        const auto slots = plans[i].slots;
        if (!slots) continue;
        auto & layer = impl->layers[i];
        layer.source = blocks[i].routed.experts;
        layer.map = ggml_new_tensor_2d(impl->host_ctx.get(), GGML_TYPE_I32, 1, expert_count);
        ggml_format_name(layer.map, "giga4.expert_slots.%zu", i);
        for (auto part : parts) {
            const auto * original = layer.source.*part;
            auto * full = ggml_new_tensor_3d(impl->gpu_ctx.get(), original->type, original->ne[0],
                                            original->ne[1], int64_t(slots) + 1);
            GGML_ASSERT(full->nb[2] == original->nb[2]);
            auto * bank = ggml_view_3d(impl->gpu_ctx.get(), full, full->ne[0], full->ne[1], slots,
                                      full->nb[1], full->nb[2], 0);
            ggml_format_name(bank, "giga4.cache.%s", original->name);
            layer.banks.*part = bank;
        }
        layer.init_lru(slots);
        impl->slots += slots;
        impl->layer_of.emplace(layer.map, i);
    }

    // Verify the exact allocator's result (including backend-private padding)
    // before requesting the allocation; the layouts above are only for planning.
    const size_t planned = ggml_backend_alloc_ctx_tensors_from_buft_size(impl->gpu_ctx.get(), buft);
    if (!planned || planned > budget_bytes) throw std::runtime_error("expert cache exceeds GPU budget");
    impl->gpu_buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(impl->gpu_ctx.get(), buft));
    impl->host_buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(impl->host_ctx.get(), host_buft));
    if (!impl->gpu_buffer || !impl->host_buffer) throw std::runtime_error("could not allocate expert cache buffers");
    GGML_ASSERT(ggml_backend_buffer_get_size(impl->gpu_buffer.get()) <= budget_bytes);
    ggml_backend_buffer_set_usage(impl->gpu_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(impl->host_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(impl->gpu_buffer.get(), 0);
    for (const auto & layer : impl->layers) {
        if (layer.map) std::fill_n(static_cast<int32_t *>(layer.map->data), expert_count, empty);
    }
    impl_ = std::move(impl);
}

ExpertBank::~ExpertBank() = default;

void ExpertBank::attach(ggml_backend_sched_t sched) {
    if (!impl_) return;
    GGML_ASSERT(sched && (!impl_->sched || impl_->sched == sched));
    impl_->sched = sched;
    ggml_backend_sched_set_copy_callback(sched, Impl::copy_weight, impl_.get());
}

ggml_tensor * ExpertBank::remap(ggml_context * ctx, ggml_cgraph * graph, ggml_backend_sched_t sched,
                                size_t il, FeedForwardWeights & experts, ggml_tensor * selected) {
    if (!impl_ || selected->ne[1] != 1) return selected;
    const auto & layer = impl_->layers[il];
    if (!layer.map) return selected;
    GGML_ASSERT(sched && impl_->sched == sched);
    auto * ids = ggml_is_contiguous(selected) ? selected : ggml_cont(ctx, selected);
    ids = ggml_reshape_1d(ctx, ids, ggml_nelements(ids));
    // Schedule any cont/reshape before the weight-induced split as well.
    ggml_build_forward_expand(graph, ids);
    auto * lookup = ggml_get_rows(ctx, layer.map, ids);
    GGML_ASSERT(ggml_backend_supports_op(impl_->gpu, lookup));
    ggml_backend_sched_set_tensor_backend(sched, lookup, impl_->gpu);
    ggml_build_forward_expand(graph, lookup);
    experts = layer.banks;
    return ggml_reshape_2d(ctx, lookup, selected->ne[0], selected->ne[1]);
}

size_t ExpertBank::bytes() const {
    return impl_ ? ggml_backend_buffer_get_size(impl_->gpu_buffer.get()) : 0;
}

void ExpertBank::log(std::ostream & out) const {
    if (!impl_) return;
    out << "expert_cache_bytes=" << bytes() << " expert_cache_layers=" << impl_->layer_of.size()
        << " expert_cache_slots=" << impl_->slots << " expert_cache_hits=" << impl_->hits
        << " expert_cache_misses=" << impl_->misses << " expert_cache_upload_bytes=" << impl_->uploaded << '\n';
}

} // namespace strata::gigachat4
