#include "dflash_graph.hpp"
#include "dflash_selector.hpp"
#include "dflash_weights.hpp"
#include "expert_bank.hpp"
#include "mtp.hpp"
#include "trunk.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::gigachat4 {
namespace {

using Token = int32_t;
using Clock = std::chrono::steady_clock;
constexpr size_t MiB = 1u << 20;
constexpr size_t graph_nodes = 32 * 1024;

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using Scheduler = std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)>;

Context context(size_t tensors, size_t graph_size = 0) {
    return Context(ggml_init({(tensors + 1) * ggml_tensor_overhead() + graph_size, nullptr, true}), ggml_free);
}

int64_t round_kv(int64_t length) {
    const auto align = mla_flash_kv_alignment;
    return (length + align - 1) / align * align;
}

enum class KvMode { f16, q8_0, q4_0 };
enum class KvRotation { off, index, all };

struct Options {
    std::string model, tokens, logits, dflash2;
    int context = 4096;
    int batch = 256;
    int threads = 12;
    int device = 0;
    int reserve_mib = 1024;
    int expert_cache_mib = 0;
    int generate = 128;
    int length = 0;
    int checkpoint_every = 0;
    int warmup = 0;
    int mtp = 0;
    int dflash_limit = 0;
    bool dflash_q8 = false;
    bool prefill_timing = false;
    KvMode kv = KvMode::f16;
    KvRotation rotation = KvRotation::off;

    int draft_depth() const { return dflash2.empty() ? mtp : (dflash_limit ? dflash_limit : 7); }
};

Options parse(int argc, char ** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (option == "--prefill-timing") {
            options.prefill_timing = true;
            continue;
        }
        if (++i == argc) throw std::runtime_error(std::string(option) + " requires a value");
        const std::string_view value = argv[i];
        auto number = [&] {
            int n = 0;
            const auto result = std::from_chars(value.data(), value.data() + value.size(), n);
            if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || n < 0)
                throw std::runtime_error("invalid value for " + std::string(option));
            return n;
        };
        if (option == "--model") options.model = value;
        else if (option == "--tokens") options.tokens = value;
        else if (option == "--dump-logits") options.logits = value;
        else if (option == "--context") options.context = number();
        else if (option == "--batch") options.batch = number();
        else if (option == "--threads") options.threads = number();
        else if (option == "--gpu") options.device = number();
        else if (option == "--reserve-mib") options.reserve_mib = number();
        else if (option == "--expert-cache-mib") options.expert_cache_mib = number();
        else if (option == "--length") options.length = number();
        else if (option == "--generate") options.generate = number();
        else if (option == "--checkpoint-every") options.checkpoint_every = number();
        else if (option == "--warmup") options.warmup = number();
        else if (option == "--mtp") options.mtp = number();
        else if (option == "--dflash2") options.dflash2 = value;
        else if (option == "--dflash2-depth") {
            options.dflash_limit = number();
            if (options.dflash_limit < 1 || options.dflash_limit > 7) {
                throw std::runtime_error("--dflash2-depth must be between 1 and 7");
            }
        } else if (option == "--dflash2-type") {
            if (value == "q8_0") options.dflash_q8 = true;
            else if (value == "bf16") options.dflash_q8 = false;
            else throw std::runtime_error("--dflash2-type must be bf16 or q8_0");
        } else if (option == "--kv") {
            if (value == "f16") options.kv = KvMode::f16;
            else if (value == "q8_0") options.kv = KvMode::q8_0;
            else if (value == "q4_0") options.kv = KvMode::q4_0;
            else throw std::runtime_error("--kv must be f16, q8_0 or q4_0");
        } else if (option == "--kv-rotation") {
            if (value == "off") options.rotation = KvRotation::off;
            else if (value == "index") options.rotation = KvRotation::index;
            else if (value == "all") options.rotation = KvRotation::all;
            else throw std::runtime_error("--kv-rotation must be off, index or all");
        } else throw std::runtime_error("unknown option " + std::string(option));
    }
    if (options.model.empty() || options.tokens.empty() || !options.context || !options.batch || !options.threads ||
        options.batch > options.context || options.batch > 512 || options.device >= ggml_backend_cuda_get_device_count()) {
        throw std::runtime_error("require a model, token input, positive context/batch/threads, batch <= 512, and a CUDA device");
    }
    if (options.kv == KvMode::f16 && options.rotation != KvRotation::off) {
        throw std::runtime_error("--kv-rotation requires a quantized cache");
    }
    if (options.checkpoint_every && (options.logits.empty() || options.checkpoint_every % options.batch)) {
        throw std::runtime_error("--checkpoint-every requires --dump-logits and a multiple of --batch");
    }
    if (options.mtp && !options.dflash2.empty()) throw std::runtime_error("select either --mtp or --dflash2");
    if ((options.dflash_q8 || options.dflash_limit) && options.dflash2.empty()) {
        throw std::runtime_error("draft precision and depth require --dflash2");
    }
    if (options.draft_depth() && (options.draft_depth() > 7 || options.batch <= options.draft_depth() ||
                                  options.kv != KvMode::f16 || options.expert_cache_mib)) {
        throw std::runtime_error("speculative decoding requires 1–7 drafts, a larger batch, FP16 and no expert bank");
    }
    return options;
}

std::vector<Token> load_tokens(const Options & options, uint32_t vocab_size) {
    // The benchmark fixture format is little-endian signed 32-bit token IDs.
    static_assert(std::endian::native == std::endian::little);
    std::ifstream in(options.tokens, std::ios::binary | std::ios::ate);
    const std::streamoff size = in.tellg();
    constexpr auto token_bytes = static_cast<std::streamoff>(sizeof(Token));
    if (size <= 0 || size % token_bytes) throw std::runtime_error("invalid token input file");
    const auto available = size / token_bytes;
    const auto count = options.length ? options.length : available;
    if (count > available || count + options.generate > options.context) {
        throw std::runtime_error("prompt and output do not fit the requested context");
    }
    std::vector<Token> tokens(static_cast<size_t>(count));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(tokens.data()), count * token_bytes) ||
        std::any_of(tokens.begin(), tokens.end(), [vocab_size](Token t) { return t < 0 || uint32_t(t) >= vocab_size; })) {
        throw std::runtime_error("could not read valid model token IDs");
    }
    return tokens;
}

Token greedy(std::span<const float> logits) {
    return static_cast<Token>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

void copy_cuda(ggml_backend_t gpu, ggml_tensor * dst, size_t doff, const ggml_tensor * src, size_t soff, size_t size) {
    if (!size) return;
    const auto bytes = [size](const ggml_tensor * t, size_t offset) {
        GGML_ASSERT(ggml_is_contiguous(t) && offset <= ggml_nbytes(t) && size <= ggml_nbytes(t) - offset);
        ggml_tensor view{};
        view.type = GGML_TYPE_I8;
        view.data = static_cast<char *>(t->data) + offset;
        view.buffer = t->view_src ? t->view_src->buffer : t->buffer;
        view.ne[0] = size;
        view.nb[0] = 1;
        for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
            view.ne[dim] = 1;
            view.nb[dim] = size;
        }
        return view;
    };
    auto from = bytes(src, soff);
    auto to = bytes(dst, doff);
    ggml_backend_tensor_copy_async(gpu, gpu, &from, &to);
}

struct CausalInputs {
    ggml_tensor * ids = nullptr;
    ggml_tensor * pos = nullptr;
    ggml_tensor * mask = nullptr;
    std::vector<Token> positions;
    std::vector<ggml_fp16_t> cells;

    void build(ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t gpu, int64_t count, int64_t width) {
        ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
        pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
        mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, count);
        ggml_set_input(ids);
        ggml_set_input(pos);
        ggml_set_input(mask);
        ggml_backend_sched_set_tensor_backend(sched, mask, gpu);
        ggml_backend_sched_set_tensor_backend(sched, pos, gpu);
        // The single-row graph can keep the old mask, appending just one cell.
        ggml_set_output(mask);
    }

    void set(std::span<const Token> tokens, int64_t start, bool extend_mask, bool attention = true, bool causal = true) {
        ggml_backend_tensor_set(ids, tokens.data(), 0, tokens.size_bytes());
        const auto count = tokens.size();
        if (extend_mask) {
            const ggml_fp16_t visible = 0;
            ggml_backend_tensor_set(mask, &visible, start * sizeof(visible), sizeof(visible));
        } else if (attention) {
            const auto width = size_t(mask->ne[0]);
            cells.resize(width * count);
            for (size_t row = 0; row < count; ++row) {
                const auto active = size_t(start) + (causal ? row + 1 : count);
                auto * base = cells.data() + row * width;
                std::fill_n(base, active, 0);
                std::fill_n(base + active, width - active, 0xfc00); // FP16 negative infinity
            }
            ggml_backend_tensor_set(mask, cells.data(), 0, cells.size() * sizeof(cells[0]));
        }
        positions.resize(count);
        for (size_t row = 0; row < count; ++row) positions[row] = static_cast<Token>(start + row);
        ggml_backend_tensor_set(pos, positions.data(), 0, count * sizeof(positions[0]));
    }
};

class MtpDecoder {
    static constexpr size_t nodes = 1024;
public:
    MtpDecoder(ggml_backend_t gpu, ggml_backend_t cpu, const Geometry & g, const Layer & layer,
               MtpWeights weights, MlaState state, ggml_tensor * pending, ggml_tensor * chain)
        : gpu_(gpu), g_(g), layer_(layer), weights_(weights), state_(state), pending_(pending), chain_(chain),
          ctx_(context(nodes, ggml_graph_overhead_custom(nodes, false))), scheduler_(nullptr, ggml_backend_sched_free) {
        ggml_backend_t backends[]{gpu, cpu};
        scheduler_.reset(ggml_backend_sched_new(backends, nullptr, 2, nodes, false, false));
        if (!ctx_ || !scheduler_) throw std::runtime_error("could not initialize MTP scheduler");
    }

    void reset() {
        graph_ = nullptr;
        mask_end_ = -1;
    }

    void observe(std::span<const Token> tokens, int64_t start, const ggml_tensor * target_hidden) {
        prepare(tokens.size(), start, false);
        // The cache-only graph has no attention mask consumer or allocation.
        inputs_.set(tokens, start, false, false);
        const auto row_size = ggml_nbytes(pending_);
        const auto shift = (tokens.size() - 1) * row_size;
        // NextN pairs token i with the target's hidden row i-1.
        copy_cuda(gpu_, input_hidden_, 0, pending_, 0, row_size);
        copy_cuda(gpu_, input_hidden_, row_size, target_hidden, 0, shift);
        copy_cuda(gpu_, pending_, 0, target_hidden, shift, row_size);
        run_graph();
    }

    void propose(Token anchor, int64_t start, std::span<Token> drafts) {
        auto * hidden = pending_;
        const auto row_size = ggml_nbytes(pending_);
        for (size_t i = 0; i < drafts.size(); ++i) {
            const auto position = start + int64_t(i);
            const bool reused = prepare(1, position, true);
            inputs_.set(std::span<const Token>(&anchor, 1), position, reused && mask_end_ == position - 1);
            mask_end_ = position;
            copy_cuda(gpu_, input_hidden_, 0, hidden, 0, row_size);
            run_graph();
            ggml_backend_tensor_get(pick_, &anchor, 0, sizeof(anchor));
            drafts[i] = anchor;
            if (i + 1 < drafts.size()) {
                copy_cuda(gpu_, chain_, 0, result_.hidden, 0, row_size);
                hidden = chain_;
            }
        }
    }

private:
    struct Shape {
        int64_t count, width;
        bool sparse, logits;
        bool operator==(const Shape &) const = default;
    };

    bool prepare(int64_t count, int64_t position, bool logits) {
        const Shape shape{count, round_kv(position + count),
                          layer_.indexer && position + count > g_.indexer_top_k, logits};
        if (graph_ && shape_ == shape) return true;
        auto * ctx = ctx_.get();
        auto * sched = scheduler_.get();
        ggml_backend_sched_reset(sched);
        ggml_reset(ctx);
        graph_ = ggml_new_graph_custom(ctx, nodes, false);
        inputs_.build(ctx, sched, gpu_, count, shape.width);
        input_hidden_ = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g_.embedding_length, count);
        ggml_set_input(input_hidden_);
        ggml_backend_sched_set_tensor_backend(sched, input_hidden_, gpu_);
        auto * row = logits ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) : nullptr;
        if (row) {
            ggml_set_input(row);
            ggml_set_output(row);
        }
        result_ = build_mtp(ctx, graph_, g_, layer_, weights_, state_, inputs_.ids, input_hidden_,
                            inputs_.pos, position, inputs_.mask, row);
        pick_ = nullptr;
        if (result_.logits) {
            pick_ = ggml_argmax(ctx, result_.logits);
            ggml_set_output(pick_);
            ggml_build_forward_expand(graph_, pick_);
        }
        if (!ggml_backend_sched_alloc_graph(sched, graph_)) throw std::runtime_error("could not allocate MTP graph");
        if (row) {
            const Token last = static_cast<Token>(count - 1);
            ggml_backend_tensor_set(row, &last, 0, sizeof(last));
        }
        shape_ = shape;
        mask_end_ = -1;
        return false;
    }

    void run_graph() {
        if (ggml_backend_sched_graph_compute(scheduler_.get(), graph_) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("MTP graph failed");
        }
    }

    ggml_backend_t gpu_;
    const Geometry & g_;
    const Layer & layer_;
    MtpWeights weights_;
    MlaState state_;
    ggml_tensor * pending_;
    ggml_tensor * chain_;
    Context ctx_;
    Scheduler scheduler_;
    CausalInputs inputs_;
    MtpResult result_{};
    Shape shape_{};
    ggml_cgraph * graph_ = nullptr;
    ggml_tensor * input_hidden_ = nullptr;
    ggml_tensor * pick_ = nullptr;
    int64_t mask_end_ = -1;
};

class DflashDecoder {
public:
    static constexpr int block = 8;

    DflashDecoder(ggml_backend_t gpu, ggml_backend_t cpu, const Geometry & g, const DflashWeights & weights,
                  std::array<MlaState, 5> state, ggml_tensor * embedding, ggml_tensor * output)
        : gpu_(gpu), geometry_(g), weights_(weights), state_(state), embedding_(embedding), output_(output),
          propose_(gpu, cpu) {}

    void append_context(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * taps, ggml_tensor * positions) {
        // Tentative rows are safe to write: advancing position exposes only
        // the accepted prefix and the next block overwrites its own rows.
        build_dflash_observe(ctx, graph, geometry_, weights_, state_, taps, positions);
    }

    void propose(Token anchor, int64_t start, std::span<Token> drafts) {
        const auto width = round_kv(start + block);
        if (width != proposal_width_) {
            auto * ctx = propose_.rebuild();
            proposal_inputs_.build(ctx, propose_.sched.get(), gpu_, block, width);
            auto * embedding = ggml_get_rows(ctx, embedding_, proposal_inputs_.ids);
            auto * hidden = build_dflash_block(ctx, propose_.graph, geometry_, weights_, state_, embedding,
                                               proposal_inputs_.pos, start, proposal_inputs_.mask);
            auto * first = ggml_view_1d(ctx, proposal_inputs_.ids, 1, 0);
            picks_ = build_dflash_selector(ctx, propose_.graph, weights_, output_, geometry_.final_logit_softcapping,
                                           hidden, first);
            propose_.allocate();
            proposal_width_ = width;
        }
        std::array<Token, block> ids;
        ids.fill(128016);
        ids[0] = anchor;
        proposal_inputs_.set(ids, start, false, true, false);
        propose_.run();
        ggml_backend_tensor_get(picks_, drafts.data(), 0, drafts.size_bytes());
    }

private:
    struct Stage {
        static constexpr size_t nodes = 4096;
        Context ctx;
        Scheduler sched;
        ggml_cgraph * graph = nullptr;

        Stage(ggml_backend_t gpu, ggml_backend_t cpu)
            : ctx(context(nodes, ggml_graph_overhead_custom(nodes, false))), sched(nullptr, ggml_backend_sched_free) {
            ggml_backend_t backends[]{gpu, cpu};
            sched.reset(ggml_backend_sched_new(backends, nullptr, 2, nodes, false, false));
            if (!ctx || !sched) throw std::runtime_error("could not initialize DFlash2 scheduler");
        }

        ggml_context * rebuild() {
            ggml_backend_sched_reset(sched.get());
            ggml_reset(ctx.get());
            graph = ggml_new_graph_custom(ctx.get(), nodes, false);
            return ctx.get();
        }

        void allocate() const {
            if (!ggml_backend_sched_alloc_graph(sched.get(), graph)) throw std::runtime_error("could not allocate DFlash2 graph");
        }

        void run() const {
            if (ggml_backend_sched_graph_compute(sched.get(), graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("DFlash2 graph failed");
            }
        }
    };

    ggml_backend_t gpu_;
    const Geometry & geometry_;
    const DflashWeights & weights_;
    std::array<MlaState, 5> state_;
    ggml_tensor * embedding_;
    ggml_tensor * output_;
    Stage propose_;
    CausalInputs proposal_inputs_;
    int64_t proposal_width_ = 0;
    ggml_tensor * picks_ = nullptr;
};

class Engine {
public:
    Engine(const Model & model, const Options & opts)
        : model_(model), geometry_(model.geometry()), capacity_(round_kv(opts.context)),
          gpu_(ggml_backend_cuda_init(opts.device), ggml_backend_free),
          cpu_(ggml_backend_cpu_init(), ggml_backend_free),
          state_ctx_(context(model.layers().size() * 2 + 7)),
          gpu_ctx_(context(model.tensors().size() + model.nextn_tensors().size())),
          cpu_ctx_(context(model.tensors().size() + model.nextn_tensors().size())),
          graph_ctx_(context(graph_nodes, ggml_graph_overhead_custom(graph_nodes, false))),
          gpu_weights_(nullptr, ggml_backend_buffer_free), gpu_state_(nullptr, ggml_backend_buffer_free),
          scheduler_(nullptr, ggml_backend_sched_free),
          blocks_(model.layers().size()), state_(blocks_.size()), trace_(opts.draft_depth() ? blocks_.size() : 0),
          logits_(size_t(geometry_.vocab_size) * (opts.draft_depth() + 1)), max_batch_(opts.batch) {
        if (!gpu_ || !cpu_ || !state_ctx_ || !gpu_ctx_ || !cpu_ctx_ || !graph_ctx_) {
            throw std::runtime_error("could not initialize ggml");
        }
        ggml_backend_cpu_set_n_threads(cpu_.get(), opts.threads);
        if (!opts.dflash2.empty()) {
            dflash_model_ = std::make_unique<DflashModel>(opts.dflash2, geometry_, gpu_.get(), opts.dflash_q8);
        }
        load_weights(opts);
        ggml_backend_t backends[]{gpu_.get(), cpu_.get()};
        scheduler_.reset(ggml_backend_sched_new(backends, nullptr, 2, graph_nodes, false, false));
        if (!scheduler_) throw std::runtime_error("could not initialize graph scheduler");
        if (expert_bank_) expert_bank_->attach(scheduler_.get());
    }

    void clear_sequence() {
        position_ = 0;
        verify_rows_ = 0;
        if (draft_) draft_->reset();
        graph_ = nullptr;
        ggml_backend_buffer_clear(gpu_state_.get(), 0);
        upload_hadamard(kv_rotation_);
        upload_hadamard(index_rotation_);
    }

    std::span<const float> evaluate(std::span<const Token> tokens, bool want_logits = true, bool decode = false,
                                    bool verify = false) {
        const int64_t count = tokens.size();
        const int64_t kv_used = round_kv(position_ + count);
        if (!count || kv_used > capacity_ || count > max_batch_ || verify_rows_ || (verify && (!can_propose() || count < 2))) {
            throw std::runtime_error("batch exceeds allocated context");
        }
        const bool sparse = geometry_.indexer_top_k && position_ + count > geometry_.indexer_top_k;
        const GraphShape shape{count, kv_used, sparse, want_logits, verify, decode && expert_bank_ && expert_bank_->bytes()};
        const bool reused = graph_ && graph_shape_ == shape;
        if (!reused) prepare(shape);
        inputs_.set(tokens, position_, reused && count == 1);
        if (ggml_backend_sched_graph_compute(scheduler_.get(), graph_) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("inference graph failed");
        }
        const auto n_logits = output_.logits ? size_t(ggml_nelements(output_.logits)) : 0;
        if (n_logits) ggml_backend_tensor_get(output_.logits, logits_.data(), 0, n_logits * sizeof(float));
        if (verify) {
            verify_rows_ = count;
        } else {
            if (draft_) draft_->observe(tokens, position_, output_.hidden);
            position_ += count;
        }
        return std::span<const float>(logits_).first(n_logits);
    }

    bool can_propose() const {
        return draft_ || (dflash_ && position_ + DflashDecoder::block <= capacity_);
    }

    void propose(Token anchor, std::span<Token> drafts) {
        GGML_ASSERT(can_propose() && !verify_rows_);
        if (draft_) draft_->propose(anchor, position_, drafts);
        else dflash_->propose(anchor, position_, drafts);
    }

    void commit(std::span<const Token> accepted) {
        const auto keep = int64_t(accepted.size());
        GGML_ASSERT((draft_ || dflash_) && keep > 0 && keep <= verify_rows_);
        const auto out_stride = ggml_row_size(GGML_TYPE_F32, geometry_.ssm_inner_size);
        for (size_t i = 0; i < state_.size(); ++i) {
            const auto & s = state_[i];
            if (!s.recurrence) continue;
            const auto & t = trace_[i];
            const size_t state_bytes = ggml_nbytes(s.recurrence);
            const size_t conv_bytes = ggml_nbytes(s.conv);
            // GGML writes recurrent snapshots newest first; convolution uses input order.
            copy_cuda(gpu_.get(), s.recurrence, 0, t.combined,
                      verify_rows_ * out_stride + (verify_rows_ - keep) * state_bytes, state_bytes);
            copy_cuda(gpu_.get(), s.conv, 0, t.convolution, (keep - 1) * conv_bytes, conv_bytes);
        }
        if (draft_) draft_->observe(accepted, position_, output_.hidden);
        position_ += keep;
        verify_rows_ = 0;
    }

    size_t workspace_mib() const {
        return (ggml_backend_sched_get_buffer_size(scheduler_.get(), gpu_.get()) + MiB - 1) / MiB;
    }

    void log_expert_bank() const {
        if (expert_bank_) expert_bank_->log(std::cerr);
    }

private:
    struct GraphShape {
        int64_t batch;
        int64_t kv_used;
        bool sparse;
        bool want_logits;
        bool verify;
        bool cached_experts;
        bool operator==(const GraphShape &) const = default;
    };

    void prepare(GraphShape shape) {
        auto * ctx = graph_ctx_.get();
        auto * sched = scheduler_.get();
        ggml_backend_sched_reset(sched);
        ggml_reset(ctx);
        graph_ = ggml_new_graph_custom(ctx, graph_nodes, false);
        inputs_.build(ctx, sched, gpu_.get(), shape.batch, shape.kv_used);
        auto * last = shape.want_logits && !shape.verify && shape.batch > 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) : nullptr;
        if (last) {
            ggml_set_input(last);
            ggml_set_output(last);
        }
        output_ = build_trunk(ctx, graph_, geometry_, model_.layers(), trunk_, state_, inputs_.ids,
                             inputs_.pos, position_, inputs_.mask, last, shape.want_logits, draft_ != nullptr, dflash_ != nullptr,
                             shape.verify ? std::span<GdnTrace>(trace_) : std::span<GdnTrace>(),
                             shape.cached_experts ? expert_bank_.get() : nullptr, sched);
        if (dflash_) dflash_->append_context(ctx, graph_, output_.draft_taps, inputs_.pos);
        if (shape.verify) {
            for (const auto & trace : trace_) {
                // The CPY destinations are views of this output-only leaf.
                if (trace.convolution) ggml_backend_sched_set_tensor_backend(sched, trace.convolution, gpu_.get());
            }
        }
        if (!ggml_backend_sched_alloc_graph(sched, graph_)) throw std::runtime_error("could not allocate inference graph");
        if (last) {
            const auto row = static_cast<int32_t>(shape.batch - 1);
            ggml_backend_tensor_set(last, &row, 0, sizeof(row));
        }
        graph_shape_ = shape;
    }

    static void upload_hadamard(ggml_tensor * matrix) {
        if (!matrix) return;
        const auto n = static_cast<unsigned>(matrix->ne[0]);
        const float unit = 1.0f / std::sqrt(static_cast<float>(n));
        std::vector<float> weights(n * n);
        for (unsigned row = 0; row < n; ++row) {
            for (unsigned col = 0; col < n; ++col) {
                weights[row * n + col] = (std::popcount(row & col) & 1) ? -unit : unit;
            }
        }
        ggml_backend_tensor_set(matrix, weights.data(), 0, ggml_nbytes(matrix));
    }

    void load_weights(const Options & opts) {
        size_t free = 0, total = 0;
        ggml_backend_cuda_get_device_memory(opts.device, &free, &total);
        const auto & g = geometry_;
        auto * state_ctx = state_ctx_.get();
        uint64_t persistent = 0;
        uint64_t recurrent_state = 0;
        const ggml_type key_type = opts.kv == KvMode::f16 ? GGML_TYPE_F16 :
                                   opts.kv == KvMode::q4_0 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
        const ggml_type index_type = key_type;
        if (g.key_length % ggml_blck_size(key_type) || g.kv_lora_rank % ggml_blck_size(key_type) ||
            g.indexer_key_length % ggml_blck_size(index_type)) {
            throw std::runtime_error("cache dimensions are not whole quantization blocks");
        }
        const bool rotate_keys = opts.rotation == KvRotation::all;
        const bool rotate_index = opts.rotation != KvRotation::off && g.indexer_key_length;
        if ((rotate_keys && (g.key_length % 64 || g.kv_lora_rank % 64)) ||
            (rotate_index && g.indexer_key_length % 128)) {
            throw std::runtime_error("cache dimensions do not support Hadamard rotation");
        }
        kv_rotation_ = rotate_keys ? ggml_new_tensor_2d(state_ctx, GGML_TYPE_F32, 64, 64) : nullptr;
        index_rotation_ = rotate_index ? ggml_new_tensor_2d(state_ctx, GGML_TYPE_F32, 128, 128) : nullptr;
        if (kv_rotation_) persistent += ggml_nbytes(kv_rotation_);
        if (index_rotation_) persistent += ggml_nbytes(index_rotation_);
        for (size_t i = 0; i < state_.size(); ++i) {
            auto & s = state_[i];
            const auto & layer = model_.layers()[i];
            if (layer.recurrent) {
                const auto channels = 2 * int64_t(g.ssm_state_size) * g.ssm_group_count + g.ssm_inner_size;
                s.conv = ggml_new_tensor_2d(state_ctx, GGML_TYPE_F32, g.ssm_conv_kernel - 1, channels);
                s.recurrence = ggml_new_tensor_3d(state_ctx, GGML_TYPE_F32, g.ssm_state_size, g.ssm_state_size, g.ssm_time_step_rank);
                recurrent_state += ggml_nbytes(s.conv) + ggml_nbytes(s.recurrence);
            } else {
                s.mla.kv = ggml_new_tensor_2d(state_ctx, key_type, g.key_length, capacity_);
                s.mla.kv_rotation = kv_rotation_;
                persistent += ggml_nbytes(s.mla.kv);
                if (layer.indexer) {
                    s.mla.index = ggml_new_tensor_2d(state_ctx, index_type, g.indexer_key_length, capacity_);
                    s.mla.index_rotation = index_rotation_;
                    persistent += ggml_nbytes(s.mla.index);
                }
            }
        }
        persistent += recurrent_state;
        MlaState draft_state{};
        ggml_tensor * pending = nullptr;
        ggml_tensor * chain = nullptr;
        if (opts.mtp) {
            draft_state.kv = ggml_new_tensor_2d(state_ctx, GGML_TYPE_F16, g.key_length, capacity_);
            if (model_.nextn_layer().indexer) {
                draft_state.index = ggml_new_tensor_2d(state_ctx, GGML_TYPE_F16, g.indexer_key_length, capacity_);
                persistent += ggml_nbytes(draft_state.index);
            }
            pending = ggml_new_tensor_1d(state_ctx, GGML_TYPE_F32, g.embedding_length);
            chain = ggml_new_tensor_1d(state_ctx, GGML_TYPE_F32, g.embedding_length);
            persistent += ggml_nbytes(draft_state.kv) + ggml_nbytes(pending) + ggml_nbytes(chain);
        }
        std::array<MlaState, 5> dflash_state{};
        if (dflash_model_) {
            for (auto & layer : dflash_state) {
                layer.kv = ggml_new_tensor_2d(state_ctx, GGML_TYPE_F16, g.key_length, capacity_);
                persistent += ggml_nbytes(layer.kv);
            }
        }
        // DSA materializes one score and one mask per query/key pair. Allow
        // additional room for grouped matmuls, radix top-k and CUDA workspaces.
        const uint64_t dsa = g.indexer_top_k && capacity_ > g.indexer_top_k
                           ? uint64_t(opts.batch) * capacity_ * (sizeof(float) + sizeof(ggml_fp16_t)) : 0;
        // The mixed-precision flash kernel expands the shared K/V latent once.
        const uint64_t expanded_k = opts.kv == KvMode::f16 ? 0 : capacity_ * g.key_length * sizeof(ggml_fp16_t);
        const uint64_t draft_scratch = opts.draft_depth() ?
            64 * MiB + (opts.mtp ? dsa : 0) +
                uint64_t(opts.draft_depth() + 1) * recurrent_state : 0;
        const uint64_t scratch = 256 * MiB + dsa + expanded_k + draft_scratch;
        const uint64_t reserve = uint64_t(opts.reserve_mib) * MiB + scratch + persistent;
        if (reserve >= free) throw std::runtime_error("insufficient VRAM for cache, workspace and requested headroom");
        const uint64_t budget = free - reserve;
        uint64_t required = 0;
        std::vector<uint64_t> experts(blocks_.size());
        const Tensor * embedding = nullptr;
        for (const auto & tensor : model_.tensors()) {
            if (tensor.routed_expert) experts[tensor.layer] += tensor.bytes;
            else if (!model_.output_tied() && tensor.info->name == "token_embd.weight") embedding = &tensor;
            else required += tensor.bytes;
        }
        const auto nextn = model_.nextn_tensors();
        const auto draft_embedding = [](const Tensor & t) {
            return std::string_view(t.info->name).ends_with(".nextn.embed_tokens.weight");
        };
        for (const auto & tensor : nextn) {
            if (!draft_embedding(tensor)) required += tensor.bytes;
        }
        if (required > budget) throw std::runtime_error("insufficient VRAM for non-routed weights");
        uint64_t gpu_weights = required;
        std::vector<bool> offload(blocks_.size());
        for (size_t i = blocks_.size(); i-- > 0;) {
            if (experts[i] <= budget - gpu_weights) gpu_weights += experts[i];
            else offload[i] = true;
        }
        const bool host_embedding = embedding && embedding->bytes > budget - gpu_weights;
        if (embedding && !host_embedding) gpu_weights += embedding->bytes;
        const auto & tensors = model_.tensors();
        std::unordered_map<std::string_view, ggml_tensor *> named;
        named.reserve(tensors.size() + nextn.size());
        std::vector<std::pair<ggml_tensor *, const Tensor *>> uploads;
        uploads.reserve(tensors.size() + nextn.size());
        uint64_t host_weights = 0;
        auto describe = [&](const Tensor & tensor, bool host) {
            const auto & info = *tensor.info;
            int64_t dims[GGML_MAX_DIMS] = {1, 1, 1, 1};
            std::copy(info.shape.begin(), info.shape.end(), dims);
            auto * descriptor = ggml_new_tensor(host ? cpu_ctx_.get() : gpu_ctx_.get(),
                                               static_cast<ggml_type>(info.type), int(info.shape.size()), dims);
            if (ggml_nbytes(descriptor) != tensor.bytes) throw std::runtime_error("GGML type mismatch: " + info.name);
            ggml_set_name(descriptor, info.name.c_str());
            if (host) {
                auto * data = const_cast<uint8_t *>(tensor.data);
                if (reinterpret_cast<uintptr_t>(data) % ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type())) {
                    throw std::runtime_error("misaligned mapped tensor: " + info.name);
                }
                Buffer buffer(ggml_backend_cpu_buffer_from_ptr(data, tensor.bytes), ggml_backend_buffer_free);
                if (!buffer || ggml_backend_tensor_alloc(buffer.get(), descriptor, data) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("could not map CPU tensor: " + info.name);
                }
                ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                cpu_buffers_.push_back(std::move(buffer));
                host_weights += tensor.bytes;
            }
            named.emplace(info.name, descriptor);
            if (!host) uploads.emplace_back(descriptor, &tensor);
        };
        for (const auto & tensor : tensors) {
            describe(tensor, (tensor.routed_expert && offload[tensor.layer]) || (host_embedding && &tensor == embedding));
        }
        for (const auto & tensor : nextn) describe(tensor, draft_embedding(tensor));
        gpu_state_.reset(ggml_backend_alloc_ctx_tensors(state_ctx, gpu_.get()));
        gpu_weights_.reset(ggml_backend_alloc_ctx_tensors(gpu_ctx_.get(), gpu_.get()));
        if (!gpu_state_ || !gpu_weights_) throw std::runtime_error("could not allocate GPU weights and state");
        clear_sequence();
        ggml_backend_buffer_set_usage(gpu_weights_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (const auto & [descriptor, tensor] : uploads) {
            ggml_backend_tensor_set(descriptor, tensor->data, 0, tensor->bytes);
        }
        bind_weights(named);
        if (opts.mtp) {
            const auto & layer = model_.nextn_layer();
            draft_ = std::make_unique<MtpDecoder>(gpu_.get(), cpu_.get(), g, layer,
                                                 bind_mtp_weights(g, layer, trunk_, named), draft_state, pending, chain);
        }
        if (dflash_model_) {
            dflash_ = std::make_unique<DflashDecoder>(gpu_.get(), cpu_.get(), g, dflash_model_->weights(),
                                                      dflash_state, trunk_.embedding, trunk_.output);
        }
        if (opts.expert_cache_mib) {
            const auto cache_budget = std::min(budget - gpu_weights, uint64_t(opts.expert_cache_mib) * MiB);
            expert_bank_ = std::make_unique<ExpertBank>(gpu_.get(), blocks_, model_.layers(), g.expert_count, cache_budget);
        }
        const auto dflash_bytes = dflash_model_ ? dflash_model_->bytes() : 0;
        std::cerr << "weights_gpu_mib=" << double(gpu_weights + dflash_bytes) / MiB << " weights_host_mib=" << double(host_weights) / MiB
                  << " state_mib=" << double(persistent) / MiB << " reserved_workspace_mib=" << double(scratch) / MiB << '\n';
    }

    void bind_weights(const std::unordered_map<std::string_view, ggml_tensor *> & named) {
        auto at = [&](const std::string & name) { return named.at(name); };
        auto norm = [&](const std::string & prefix) -> GatedNormWeights {
            return {at(prefix + ".weight"), at(prefix + "_gate_up.weight"), at(prefix + "_gate_down.weight")};
        };
        auto * emb = at("token_embd.weight");
        trunk_ = {emb, norm("output_norm"), model_.output_tied() ? emb : at("output.weight"), blocks_};
        for (size_t i = 0; i < blocks_.size(); ++i) {
            const std::string prefix = "blk." + std::to_string(i) + '.';
            auto get = [&](std::string_view name) { return at(prefix + std::string(name)); };
            auto & w = blocks_[i];
            const auto & layer = model_.layers()[i];
            w.attn_norm = norm(prefix + "attn_norm");
            w.attn_post = norm(prefix + "post_attention_norm");
            w.ffn_norm = norm(prefix + "ffn_norm");
            w.ffn_post = norm(prefix + "post_ffw_norm");
            if (layer.recurrent) {
                w.gdn = {get("attn_qkv.weight"), get("attn_gate.weight"), get("ssm_beta.weight"), get("ssm_alpha.weight"),
                         get("ssm_dt.bias"), get("ssm_a"), get("ssm_conv1d.weight"), get("ssm_norm.weight"), get("ssm_out.weight")};
            } else {
                w.mla.wq_a = get("attn_q_a.weight");
                w.mla.attn_q_a_norm = get("attn_q_a_norm.weight");
                w.mla.attn_q_a_norm_gate_up = get("attn_q_a_norm_gate_up.weight");
                w.mla.attn_q_a_norm_gate_down = get("attn_q_a_norm_gate_down.weight");
                w.mla.wq_b = get("attn_q_b.weight");
                w.mla.wkv_a_mqa = get("attn_kv_a_mqa.weight");
                w.mla.attn_kv_a_norm = get("attn_kv_a_norm.weight");
                w.mla.attn_kv_a_norm_gate_up = get("attn_kv_a_norm_gate_up.weight");
                w.mla.attn_kv_a_norm_gate_down = get("attn_kv_a_norm_gate_down.weight");
                w.mla.wk_b = get("attn_k_b.weight");
                w.mla.wv_b = get("attn_v_b.weight");
                w.mla.wqkv_gate = get("attn_gate.weight");
                w.mla.wo = get("attn_output.weight");
                if (layer.indexer) {
                    w.mla.indexer_attn_q_b = get("indexer.attn_q_b.weight");
                    w.mla.indexer_attn_k = get("indexer.attn_k.weight");
                    w.mla.indexer_k_norm = get("indexer.k_norm.weight");
                    w.mla.indexer_proj = get("indexer.proj.weight");
                }
            }
            if (layer.dense) {
                w.dense = {get("ffn_up.weight"), get("ffn_gate.weight"), get("ffn_down.weight")};
            } else {
                w.dense = {get("ffn_up_shexp.weight"), get("ffn_gate_shexp.weight"), get("ffn_down_shexp.weight")};
                w.routed = {{get("ffn_up_exps.weight"), get("ffn_gate_exps.weight"), get("ffn_down_exps.weight")},
                            get("ffn_gate_inp.weight"), get("exp_probs_b.bias")};
            }
        }
    }

    const Model & model_;
    const Geometry & geometry_;
    int64_t capacity_;
    int64_t position_ = 0;
    int64_t verify_rows_ = 0;
    Backend gpu_, cpu_;
    Context state_ctx_, gpu_ctx_, cpu_ctx_, graph_ctx_;
    Buffer gpu_weights_, gpu_state_;
    std::vector<Buffer> cpu_buffers_;
    std::unique_ptr<ExpertBank> expert_bank_;
    std::unique_ptr<MtpDecoder> draft_;
    std::unique_ptr<DflashModel> dflash_model_;
    std::unique_ptr<DflashDecoder> dflash_;
    Scheduler scheduler_;
    std::vector<BlockWeights> blocks_;
    std::vector<BlockState> state_;
    std::vector<GdnTrace> trace_;
    TrunkWeights trunk_{};
    std::vector<float> logits_;
    int max_batch_;
    CausalInputs inputs_;
    GraphShape graph_shape_{};
    ggml_cgraph * graph_ = nullptr;
    TrunkResult output_{};
    ggml_tensor * kv_rotation_ = nullptr;
    ggml_tensor * index_rotation_ = nullptr;
};

int run(int argc, char ** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "strata-gigachat4 --model FILE --tokens PROMPT.i32 [--context N] [--batch N] [--gpu N]\n"
                     "                 [--threads N] [--reserve-mib N] [--expert-cache-mib N] [--warmup N]\n"
                     "                 [--length N] [--generate N] [--mtp N | --dflash2 MODEL.safetensors]\n"
                     "                 [--dflash2-type bf16|q8_0] [--dflash2-depth N]\n"
                     "                 [--kv f16|q8_0|q4_0] [--kv-rotation off|index|all]\n"
                     "                 [--dump-logits FILE | --dump-logits PREFIX --checkpoint-every N]\n"
                     "                 [--prefill-timing]\n";
        return 0;
    }
    const auto options = parse(argc, argv);
    const Model model(options.model, options.mtp != 0);
    if (uint32_t(options.context) > model.geometry().context_length) throw std::runtime_error("context exceeds model maximum");
    const auto tokens = load_tokens(options, model.geometry().vocab_size);
    if (size_t(options.warmup) > tokens.size()) throw std::runtime_error("warmup exceeds the input length");
    Engine engine(model, options);
    const std::span<const Token> prompt(tokens);
    if (options.warmup) {
        const auto warmup = size_t(options.warmup);
        for (size_t offset = 0; offset < warmup;) {
            const auto count = std::min<size_t>(options.batch, warmup - offset);
            engine.evaluate(prompt.subspan(offset, count), true);
            offset += count;
        }
        engine.clear_sequence();
    }
    auto elapsed = [](Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); };
    std::vector<double> chunk_s;
    if (options.prefill_timing) chunk_s.reserve((prompt.size() + options.batch - 1) / options.batch);
    auto start = Clock::now();
    std::span<const float> logits;
    double dump_s = 0;
    for (size_t offset = 0; offset < prompt.size();) {
        const auto count = std::min<size_t>(options.batch, prompt.size() - offset);
        const auto end = offset + count;
        const bool final = end == prompt.size();
        const bool dump = !options.logits.empty() &&
                          (final || (options.checkpoint_every && end % options.checkpoint_every == 0));
        const auto chunk_start = options.prefill_timing ? Clock::now() : Clock::time_point{};
        logits = engine.evaluate(prompt.subspan(offset, count), dump || (final && options.generate));
        if (options.prefill_timing) chunk_s.push_back(elapsed(chunk_start));
        offset = end;
        if (!dump) continue;
        const auto dump_start = Clock::now();
        const auto path = options.checkpoint_every ? options.logits + '-' + std::to_string(offset) + ".f32" : options.logits;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out.write(reinterpret_cast<const char *>(logits.data()), logits.size_bytes())) {
            throw std::runtime_error("could not write logits to " + path);
        }
        dump_s += elapsed(dump_start);
    }
    const double prompt_s = elapsed(start) - dump_s;
    start = Clock::now();
    int generated = 0;
    size_t offered = 0, accepted = 0, rounds = 0;
    double propose_s = 0, verify_s = 0, commit_s = 0;
    auto emit = [&](Token id) {
        if (generated++) std::cout << ',';
        std::cout << id;
    };
    if (options.generate) {
        Token anchor = greedy(logits);
        emit(anchor);
        std::array<Token, 8> window{};
        const size_t vocab = model.geometry().vocab_size;
        while (generated < options.generate) {
            const auto n = engine.can_propose() ? std::min(options.draft_depth(), options.generate - generated - 1) : 0;
            if (!n) {
                anchor = greedy(engine.evaluate(std::span<const Token>(&anchor, 1), true, true));
                emit(anchor);
                continue;
            }
            window[0] = anchor;
            const auto tokens_to_verify = std::span(window).first(n + 1);
            auto phase = Clock::now();
            engine.propose(anchor, tokens_to_verify.subspan(1));
            propose_s += elapsed(phase);
            phase = Clock::now();
            offered += n;
            const auto rows = engine.evaluate(tokens_to_verify, true, true, true);
            size_t keep = 1;
            for (;;) {
                anchor = greedy(rows.subspan((keep - 1) * vocab, vocab));
                if (keep == tokens_to_verify.size() || anchor != tokens_to_verify[keep]) break;
                emit(anchor);
                ++keep;
            }
            verify_s += elapsed(phase);
            phase = Clock::now();
            engine.commit(tokens_to_verify.first(keep));
            commit_s += elapsed(phase);
            ++rounds;
            accepted += keep - 1;
            emit(anchor);
        }
    }
    const double decode_s = elapsed(start);
    std::cout << '\n';
    std::cerr << std::fixed << std::setprecision(4) << "prompt_tokens=" << tokens.size() << " prompt_s=" << prompt_s
              << " prompt_tok_s=" << tokens.size() / prompt_s << " decode_tokens=" << options.generate
              << " decode_s=" << decode_s;
    if (options.generate > 1) std::cerr << " decode_tok_s=" << (options.generate - 1) / decode_s;
    std::cerr << '\n';
    std::cerr << "graph_gpu_mib=" << engine.workspace_mib() << '\n';
    if (options.prefill_timing) {
        std::cerr << std::setprecision(8);
        for (size_t i = 0; i < chunk_s.size(); ++i) {
            const auto begin = i * options.batch;
            const auto end = std::min<size_t>(begin + options.batch, prompt.size());
            std::cerr << "prefill_chunk=" << begin << ' ' << end << ' ' << chunk_s[i] << '\n';
        }
        std::cerr << std::setprecision(4);
    }
    engine.log_expert_bank();
    if (options.draft_depth()) {
        const std::string_view label = options.mtp ? "mtp" : "dflash2";
        std::cerr << label << "_draft_generated=" << offered << ' ' << label << "_draft_accepted=" << accepted
                  << ' ' << label << "_rounds=" << rounds << ' ' << label << "_propose_s=" << propose_s
                  << ' ' << label << "_verify_s=" << verify_s << ' ' << label << "_commit_s=" << commit_s << '\n';
    }
    return 0;
}

} // namespace
} // namespace strata::gigachat4

int main(int argc, char ** argv) {
    try {
        return strata::gigachat4::run(argc, argv);
    } catch (const std::exception & error) {
        std::cerr << "strata-gigachat4: " << error.what() << '\n';
        return 1;
    }
}
