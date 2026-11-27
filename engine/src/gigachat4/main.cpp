#include "expert_bank.hpp"
#include "trunk.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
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
    std::string model, tokens, logits;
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
    KvMode kv = KvMode::f16;
    KvRotation rotation = KvRotation::off;
};

Options parse(int argc, char ** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option = argv[i];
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
        else if (option == "--kv") {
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

class Engine {
public:
    Engine(const Model & model, const Options & opts)
        : model_(model), geometry_(model.geometry()), capacity_(round_kv(opts.context)),
          gpu_(ggml_backend_cuda_init(opts.device), ggml_backend_free),
          cpu_(ggml_backend_cpu_init(), ggml_backend_free),
          state_ctx_(context(model.layers().size() * 2 + 2)),
          gpu_ctx_(context(model.tensors().size())),
          cpu_ctx_(context(model.tensors().size())),
          graph_ctx_(context(graph_nodes, ggml_graph_overhead_custom(graph_nodes, false))),
          gpu_weights_(nullptr, ggml_backend_buffer_free), gpu_state_(nullptr, ggml_backend_buffer_free),
          scheduler_(nullptr, ggml_backend_sched_free),
          blocks_(model.layers().size()), state_(blocks_.size()), logits_(geometry_.vocab_size),
          positions_(opts.batch) {
        if (!gpu_ || !cpu_ || !state_ctx_ || !gpu_ctx_ || !cpu_ctx_ || !graph_ctx_) {
            throw std::runtime_error("could not initialize ggml");
        }
        ggml_backend_cpu_set_n_threads(cpu_.get(), opts.threads);
        load_weights(opts);
        ggml_backend_t backends[]{gpu_.get(), cpu_.get()};
        scheduler_.reset(ggml_backend_sched_new(backends, nullptr, 2, graph_nodes, false, false));
        if (!scheduler_) throw std::runtime_error("could not initialize graph scheduler");
        if (expert_bank_) expert_bank_->attach(scheduler_.get());
    }

    void clear_sequence() {
        position_ = 0;
        graph_ = nullptr;
        ggml_backend_buffer_clear(gpu_state_.get(), 0);
        upload_hadamard(kv_rotation_);
        upload_hadamard(index_rotation_);
    }

    std::span<const float> evaluate(std::span<const Token> tokens, bool want_logits = true, bool decode = false) {
        const int64_t count = tokens.size();
        const int64_t kv_used = round_kv(position_ + count);
        if (!count || kv_used > capacity_ || count > int64_t(positions_.size())) {
            throw std::runtime_error("batch exceeds allocated context");
        }
        const bool sparse = geometry_.indexer_top_k && position_ + count > geometry_.indexer_top_k;
        const GraphShape shape{count, kv_used, sparse, want_logits, decode && expert_bank_ && expert_bank_->bytes()};
        const bool reused = graph_ && graph_shape_ == shape;
        if (!reused) prepare(shape);
        ggml_backend_tensor_set(input_ids_, tokens.data(), 0, tokens.size_bytes());
        if (reused && count == 1) {
            // Only the newly appended position changes visibility in a decode row.
            const ggml_fp16_t visible = 0;
            ggml_backend_tensor_set(input_mask_, &visible, position_ * sizeof(visible), sizeof(visible));
        } else {
            mask_.resize(kv_used * count);
            for (int64_t row = 0; row < count; ++row) {
                auto * base = mask_.data() + row * kv_used;
                const auto active = position_ + row + 1;
                std::fill_n(base, active, 0);
                std::fill_n(base + active, kv_used - active, 0xfc00); // FP16 negative infinity
            }
            ggml_backend_tensor_set(input_mask_, mask_.data(), 0, mask_.size() * sizeof(ggml_fp16_t));
        }
        for (int64_t row = 0; row < count; ++row) positions_[row] = static_cast<int32_t>(position_ + row);
        ggml_backend_tensor_set(input_pos_, positions_.data(), 0, count * sizeof(int32_t));
        if (ggml_backend_sched_graph_compute(scheduler_.get(), graph_) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("inference graph failed");
        }
        if (output_) ggml_backend_tensor_get(output_, logits_.data(), 0, logits_.size() * sizeof(float));
        position_ += count;
        return output_ ? std::span<const float>(logits_) : std::span<const float>();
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
        bool cached_experts;
        bool operator==(const GraphShape &) const = default;
    };

    void prepare(GraphShape shape) {
        auto * ctx = graph_ctx_.get();
        auto * sched = scheduler_.get();
        ggml_backend_sched_reset(sched);
        ggml_reset(ctx);
        graph_ = ggml_new_graph_custom(ctx, graph_nodes, false);
        input_ids_ = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, shape.batch);
        input_pos_ = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, shape.batch);
        input_mask_ = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, shape.kv_used, shape.batch);
        auto * last = shape.want_logits && shape.batch > 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) : nullptr;
        ggml_set_input(input_ids_);
        ggml_set_input(input_pos_);
        ggml_set_input(input_mask_);
        // Keep the cached mask in VRAM: decode appends one cell, not a full H2D copy.
        ggml_backend_sched_set_tensor_backend(sched, input_mask_, gpu_.get());
        ggml_backend_sched_set_tensor_backend(sched, input_pos_, gpu_.get());
        // Decode extends the previous mask, so its storage must survive the graph.
        ggml_set_output(input_mask_);
        if (last) {
            ggml_set_input(last);
            ggml_set_output(last);
        }
        output_ = build_trunk(ctx, graph_, geometry_, model_.layers(), trunk_, state_, input_ids_,
                              input_pos_, position_, input_mask_, last, shape.want_logits,
                              shape.cached_experts ? expert_bank_.get() : nullptr, sched);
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
                persistent += ggml_nbytes(s.conv) + ggml_nbytes(s.recurrence);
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
        // DSA materializes one score and one mask per query/key pair. Allow
        // additional room for grouped matmuls, radix top-k and CUDA workspaces.
        const uint64_t dsa = g.indexer_top_k && capacity_ > g.indexer_top_k
                           ? uint64_t(opts.batch) * capacity_ * (sizeof(float) + sizeof(ggml_fp16_t)) : 0;
        // The mixed-precision flash kernel expands the shared K/V latent once.
        const uint64_t expanded_k = opts.kv == KvMode::f16 ? 0 : capacity_ * g.key_length * sizeof(ggml_fp16_t);
        const uint64_t scratch = 256 * MiB + dsa + expanded_k;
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
        named.reserve(tensors.size());
        std::vector<ggml_tensor *> descriptors;
        descriptors.reserve(tensors.size());
        uint64_t host_weights = 0;
        for (const auto & tensor : tensors) {
            const auto & info = *tensor.info;
            const bool host = (tensor.routed_expert && offload[tensor.layer]) || (host_embedding && &tensor == embedding);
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
            descriptors.push_back(host ? nullptr : descriptor);
        }
        gpu_state_.reset(ggml_backend_alloc_ctx_tensors(state_ctx, gpu_.get()));
        gpu_weights_.reset(ggml_backend_alloc_ctx_tensors(gpu_ctx_.get(), gpu_.get()));
        if (!gpu_state_ || !gpu_weights_) throw std::runtime_error("could not allocate GPU weights and state");
        clear_sequence();
        ggml_backend_buffer_set_usage(gpu_weights_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (descriptors[i]) {
                ggml_backend_tensor_set(descriptors[i], tensors[i].data, 0, tensors[i].bytes);
            }
        }
        bind_weights(named);
        if (opts.expert_cache_mib) {
            const auto cache_budget = std::min(budget - gpu_weights, uint64_t(opts.expert_cache_mib) * MiB);
            expert_bank_ = std::make_unique<ExpertBank>(gpu_.get(), blocks_, model_.layers(), g.expert_count, cache_budget);
        }
        std::cerr << "weights_gpu_mib=" << double(gpu_weights) / MiB << " weights_host_mib=" << double(host_weights) / MiB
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
    Backend gpu_, cpu_;
    Context state_ctx_, gpu_ctx_, cpu_ctx_, graph_ctx_;
    Buffer gpu_weights_, gpu_state_;
    std::vector<Buffer> cpu_buffers_;
    std::unique_ptr<ExpertBank> expert_bank_;
    Scheduler scheduler_;
    std::vector<BlockWeights> blocks_;
    std::vector<BlockState> state_;
    TrunkWeights trunk_{};
    std::vector<float> logits_;
    std::vector<int32_t> positions_;
    std::vector<ggml_fp16_t> mask_;
    GraphShape graph_shape_{};
    ggml_cgraph * graph_ = nullptr;
    ggml_tensor * input_ids_ = nullptr;
    ggml_tensor * input_pos_ = nullptr;
    ggml_tensor * input_mask_ = nullptr;
    ggml_tensor * output_ = nullptr;
    ggml_tensor * kv_rotation_ = nullptr;
    ggml_tensor * index_rotation_ = nullptr;
};

int run(int argc, char ** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "strata-gigachat4 --model FILE --tokens PROMPT.i32 [--context N] [--batch N] [--gpu N]\n"
                     "                 [--threads N] [--reserve-mib N] [--expert-cache-mib N] [--warmup N]\n"
                     "                 [--length N] [--generate N]\n"
                     "                 [--kv f16|q8_0|q4_0] [--kv-rotation off|index|all]\n"
                     "                 [--dump-logits FILE | --dump-logits PREFIX --checkpoint-every N]\n";
        return 0;
    }
    const auto options = parse(argc, argv);
    const Model model(options.model);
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
    auto start = Clock::now();
    std::span<const float> logits;
    double dump_s = 0;
    for (size_t offset = 0; offset < prompt.size();) {
        const auto count = std::min<size_t>(options.batch, prompt.size() - offset);
        const auto end = offset + count;
        const bool final = end == prompt.size();
        const bool dump = !options.logits.empty() &&
                          (final || (options.checkpoint_every && end % options.checkpoint_every == 0));
        logits = engine.evaluate(prompt.subspan(offset, count), dump || (final && options.generate));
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
    for (int i = 0; i < options.generate; ++i) {
        const auto next = static_cast<Token>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (i) std::cout << ',';
        std::cout << next;
        if (i + 1 < options.generate) logits = engine.evaluate(std::span<const Token>(&next, 1), true, true);
    }
    const double decode_s = elapsed(start);
    std::cout << '\n';
    std::cerr << std::fixed << std::setprecision(4) << "prompt_tokens=" << tokens.size() << " prompt_s=" << prompt_s
              << " prompt_tok_s=" << tokens.size() / prompt_s << " decode_tokens=" << options.generate
              << " decode_s=" << decode_s;
    if (options.generate > 1) std::cerr << " decode_tok_s=" << (options.generate - 1) / decode_s;
    std::cerr << '\n';
    std::cerr << "graph_gpu_mib=" << engine.workspace_mib() << '\n';
    engine.log_expert_bank();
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
