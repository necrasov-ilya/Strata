#include "dflash_weights.hpp"

#include "../image/vae/safetensors_lite.hpp"

#include "ggml-alloc.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace strata::gigachat4 {
namespace {

// Fixed geometry from the official GigaChat4-37B DFlash2 checkpoint.
constexpr int64_t embd = 2560, vocab = 128256, target_layers = 32;
constexpr int64_t heads = 32, q_rank = 1536, kv_rank = 512;
constexpr int64_t nope = 128, rot = 64, value = 128;
constexpr int64_t norm_rank = 16, ffn_width = 8192;
constexpr int64_t tap_count = 2, group_count = embd / 16, side_count = 2;
constexpr int64_t selector_rank = 256;
constexpr auto draft_layers = std::tuple_size_v<decltype(DflashWeights::layers)>;
constexpr std::size_t raw_tensor_count = 10 + 31 * draft_layers;
static_assert(std::endian::native == std::endian::little && sizeof(ggml_bf16_t) == 2);

[[noreturn]] void fail(const std::string & reason) {
    throw std::runtime_error("GigaChat4 DFlash2: " + reason);
}

void check_geometry(const Geometry & g) {
    if (g.embedding_length != embd || g.vocab_size != vocab || g.trunk_layers != target_layers ||
        g.norm_gate_rank != norm_rank || g.q_lora_rank != q_rank || g.kv_lora_rank != kv_rank ||
        g.key_length != kv_rank + rot || g.value_length != kv_rank || g.mla_key_length != nope + rot ||
        g.mla_value_length != value || g.rope_dimensions != rot) {
        fail("draft requires the GigaChat4-37B target geometry");
    }
    if (g.rms_norm_epsilon != 1e-6f || g.final_logit_softcapping != 30.0f ||
        g.rope_original_context_length != 32768 || g.rope_freq_base != 100000.0f ||
        g.rope_freq_scale != 1.0f / 32.0f || g.rope_ext_factor != 1.0f ||
        g.rope_yarn_beta_fast != 32.0f || g.rope_yarn_beta_slow != 1.0f || g.rope_yarn_log_mul != 1.0f) {
        fail("target RMS, logit softcap or YaRN settings do not match the official draft");
    }
}

struct Upload {
    const image::StTensor * raw;
    ggml_tensor * tensor;
    ggml_tensor * v = nullptr; // non-null only for the split KV-B projection
};

void upload_weights(std::ifstream & stream, const std::vector<Upload> & uploads, std::size_t max_bytes, bool compact) {
    // Reuse one buffer for sequential reads and only stage the absorbed K transpose.
    const auto raw = std::make_unique_for_overwrite<ggml_bf16_t[]>(max_bytes / sizeof(ggml_bf16_t));
    const auto k = std::make_unique_for_overwrite<ggml_bf16_t[]>(heads * kv_rank * nope);
    std::array<float, side_count * tap_count * embd> pointwise;
    constexpr int64_t tile_rows = 64;
    constexpr int64_t max_quant_width = embd * draft_layers;
    std::unique_ptr<float[]> widened;
    std::unique_ptr<uint8_t[]> packed;
    if (compact) {
        widened = std::make_unique_for_overwrite<float[]>(tile_rows * max_quant_width);
        packed = std::make_unique_for_overwrite<uint8_t[]>(tile_rows * ggml_row_size(GGML_TYPE_Q8_0, max_quant_width));
    }
    const auto upload_q8 = [&](ggml_tensor * dst, const ggml_bf16_t * rows, int64_t n_rows, size_t start) {
        const auto width = dst->ne[0];
        const auto row_bytes = dst->nb[1];
        GGML_ASSERT(compact && width <= max_quant_width);
        for (int64_t r = 0; r < n_rows; r += tile_rows) {
            const auto n = std::min(tile_rows, n_rows - r);
            ggml_bf16_to_fp32_row(rows + r * width, widened.get(), n * width);
            const auto bytes = ggml_quantize_chunk(GGML_TYPE_Q8_0, widened.get(), packed.get(), 0, n, width, nullptr);
            GGML_ASSERT(bytes == n * row_bytes);
            ggml_backend_tensor_set(dst, packed.get(), start + r * row_bytes, bytes);
        }
    };
    for (const auto & upload : uploads) {
        const auto bytes = upload.raw->end - upload.raw->begin;
        auto * dst = upload.tensor;
        if (!stream.read(reinterpret_cast<char *>(raw.get()), static_cast<std::streamsize>(bytes))) {
            fail("short read for tensor '" + std::string(dst->name) + "'");
        }
        if (upload.v) {
            // PyTorch [head][nope + value][rank] stores contiguous input rows.
            // GGML W_K is [nope, rank, head], W_V is [rank, value, head].
            constexpr auto raw_head = (nope + value) * kv_rank;
            for (int64_t h = 0; h < heads; ++h) {
                const auto * src = raw.get() + h * raw_head;
                auto * key = k.get() + h * kv_rank * nope;
                for (int64_t r = 0; r < kv_rank; ++r) {
                    for (int64_t d = 0; d < nope; ++d) key[r * nope + d] = src[d * kv_rank + r];
                }
            }
            if (dst->type == GGML_TYPE_Q8_0) {
                upload_q8(dst, k.get(), heads * kv_rank, 0);
                for (int64_t h = 0; h < heads; ++h) {
                    upload_q8(upload.v, raw.get() + h * raw_head + nope * kv_rank, value, h * upload.v->nb[2]);
                }
            } else {
                ggml_backend_tensor_set(dst, k.get(), 0, ggml_nbytes(dst));
                const auto v_head_bytes = upload.v->nb[2];
                ggml_backend_tensor_set_2d(upload.v, raw.get() + nope * kv_rank, 0, v_head_bytes,
                                           heads, v_head_bytes, raw_head * sizeof(ggml_bf16_t));
            }
        } else if (dst->type == GGML_TYPE_F32) {
            // CUDA binary broadcast does not support F32 activations with BF16 RHS.
            // Widen only the norm scales and grouped convolution base kernels.
            ggml_bf16_to_fp32_row(raw.get(), pointwise.data(), ggml_nelements(dst));
            ggml_backend_tensor_set(dst, pointwise.data(), 0, ggml_nbytes(dst));
        } else if (dst->type == GGML_TYPE_Q8_0) {
            upload_q8(dst, raw.get(), ggml_nrows(dst), 0);
        } else {
            ggml_backend_tensor_set(dst, raw.get(), 0, bytes);
        }
    }
}

} // namespace

DflashModel::DflashModel(const std::string & path, const Geometry & geometry, ggml_backend_t gpu, bool compact) {
    check_geometry(geometry);
    if (!gpu || ggml_backend_dev_type(ggml_backend_get_device(gpu)) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        fail("draft weights require a GPU backend");
    }
    if (!path.ends_with(".safetensors")) fail("expected the BF16 draft model.safetensors file");
    image::StFile file;
    if (const auto error = image::st_read_header(path, file); !error.empty()) fail(error);

    // KV-B is the only raw tensor represented by two GGML tensors.
    ctx_.reset(ggml_init({(raw_tensor_count + draft_layers + 1) * ggml_tensor_overhead(), nullptr, true}));
    if (!ctx_) fail("could not allocate weight metadata");
    auto * ctx = ctx_.get();
    std::vector<Upload> uploads;
    uploads.reserve(raw_tensor_count);
    const auto require = [&](const std::string & name, std::initializer_list<int64_t> shape) {
        const auto found = file.tensors.find(name);
        if (found == file.tensors.end()) fail("missing tensor '" + name + "'");
        const auto & raw = found->second;
        if (!std::equal(shape.begin(), shape.end(), raw.shape.begin(), raw.shape.end())) {
            fail("wrong shape for tensor '" + name + "'");
        }
        if (raw.dtype != "BF16") fail("expected BF16 tensor '" + name + "'");
        uint64_t bytes = sizeof(ggml_bf16_t);
        for (const auto dim : shape) bytes *= dim;
        if (raw.end - raw.begin != bytes) fail("wrong byte size for tensor '" + name + "'");
        return &raw;
    };
    const auto bind = [&](const std::string & name, std::initializer_list<int64_t> shape,
                          ggml_type type = GGML_TYPE_BF16) {
        const auto * raw = require(name, shape);
        int64_t extents[GGML_MAX_DIMS];
        std::reverse_copy(shape.begin(), shape.end(), extents);
        auto * tensor = ggml_new_tensor(ctx, type, static_cast<int>(shape.size()), extents);
        ggml_set_name(tensor, name.c_str());
        uploads.push_back({raw, tensor});
        return tensor;
    };
    const auto mat_type = compact ? GGML_TYPE_Q8_0 : GGML_TYPE_BF16;
    const auto norm = [&](const std::string & stem, int64_t width) -> GatedNormWeights {
        return {
            bind(stem + ".weight", {width}, GGML_TYPE_F32),
            bind(stem + ".gate_up_projection.weight", {norm_rank, width}),
            bind(stem + ".gate_down_projection.weight", {width, norm_rank}),
        };
    };
    const auto conv = [&](const std::string & stem) -> DflashConvWeights {
        return {
            bind(stem + ".base_kernel", {side_count, tap_count, embd}, GGML_TYPE_F32),
            bind(stem + ".kernel_projection.weight", {side_count * tap_count * group_count, embd}, mat_type),
        };
    };

    weights_.projection = bind("fc.weight", {embd, embd * draft_layers}, mat_type);
    weights_.input_norm = norm("hidden_norm", embd); // Applied to the projected target context.
    weights_.output_norm = norm("norm", embd);
    weights_.selector_proj = bind("candidate_selector.hidden_projection.weight", {selector_rank, embd});
    weights_.predecessor = bind("candidate_selector.predecessor_codebook", {vocab, selector_rank});
    weights_.successor = bind("candidate_selector.successor_codebook", {vocab, selector_rank});
    for (std::size_t i = 0; i < weights_.layers.size(); ++i) {
        auto & layer = weights_.layers[i];
        const auto prefix = "layers." + std::to_string(i) + '.';
        // DFlashDecoderLayer finishes the output convolution and post-self-attention
        // norm before the residual add; post_attention_layernorm is actually pre-FFN.
        layer.input_norm = norm(prefix + "input_layernorm", embd);
        layer.attention_post = norm(prefix + "post_self_attn_layernorm", embd);
        layer.ffn_norm = norm(prefix + "post_attention_layernorm", embd);
        layer.ffn_post = norm(prefix + "post_feedforward_layernorm", embd);
        layer.ffn = {
            bind(prefix + "mlp.up_proj.weight", {ffn_width, embd}, mat_type),
            bind(prefix + "mlp.gate_proj.weight", {ffn_width, embd}, mat_type),
            bind(prefix + "mlp.down_proj.weight", {embd, ffn_width}, mat_type),
        };
        layer.attention_conv = conv(prefix + "attention_conv");
        layer.ffn_conv = conv(prefix + "mlp_conv");

        auto & mla = layer.mla;
        const auto attn = prefix + "self_attn.";
        mla.wq_a = bind(attn + "q_a_proj.weight", {q_rank, embd}, mat_type);
        mla.wq_b = bind(attn + "q_b_proj.weight", {heads * (nope + rot), q_rank}, mat_type);
        mla.wkv_a_mqa = bind(attn + "kv_a_proj_with_mqa.weight", {kv_rank + rot, embd}, mat_type);
        const auto q_norm = norm(attn + "q_a_layernorm", q_rank);
        mla.attn_q_a_norm = q_norm.weight;
        mla.attn_q_a_norm_gate_up = q_norm.up;
        mla.attn_q_a_norm_gate_down = q_norm.down;
        const auto kv_norm = norm(attn + "kv_a_layernorm", kv_rank);
        mla.attn_kv_a_norm = kv_norm.weight;
        mla.attn_kv_a_norm_gate_up = kv_norm.up;
        mla.attn_kv_a_norm_gate_down = kv_norm.down;
        const auto * kv_b = require(attn + "kv_b_proj.weight", {heads * (nope + value), kv_rank});
        mla.wk_b = ggml_new_tensor_3d(ctx, mat_type, nope, kv_rank, heads);
        mla.wv_b = ggml_new_tensor_3d(ctx, mat_type, kv_rank, value, heads);
        ggml_set_name(mla.wk_b, (attn + "kv_b_proj.key").c_str());
        ggml_set_name(mla.wv_b, (attn + "kv_b_proj.value").c_str());
        uploads.push_back({kv_b, mla.wk_b, mla.wv_b});
        mla.wqkv_gate = bind(attn + "gate_proj.weight", {heads * value, embd}, mat_type);
        mla.wo = bind(attn + "o_proj.weight", {embd, heads * value}, mat_type);
    }

    if (file.tensors.size() != uploads.size()) fail("unexpected tensors in " + path);
    std::sort(uploads.begin(), uploads.end(), [](const Upload & a, const Upload & b) {
        return a.raw->begin < b.raw->begin;
    });
    uint64_t end = 0;
    std::size_t max_bytes = 0;
    for (const auto & upload : uploads) {
        if (upload.raw->begin != end) fail("noncontiguous or overlapping tensor payloads in " + path);
        end = upload.raw->end;
        max_bytes = std::max(max_bytes, static_cast<std::size_t>(end - upload.raw->begin));
    }
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const std::streamoff length = stream.tellg();
    if (length < 0 || static_cast<uint64_t>(length) != file.data_start + end ||
        !stream.seekg(static_cast<std::streamoff>(file.data_start))) {
        fail("invalid tensor data length in " + path);
    }

    buffer_.reset(ggml_backend_alloc_ctx_tensors(ctx, gpu));
    if (!buffer_) fail("could not allocate draft weights on device");
    ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    upload_weights(stream, uploads, max_bytes, compact);
}

DflashModel::~DflashModel() = default;

std::size_t DflashModel::bytes() const {
    return ggml_backend_buffer_get_size(buffer_.get());
}

} // namespace strata::gigachat4
