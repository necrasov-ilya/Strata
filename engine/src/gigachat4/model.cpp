#include "strata/gigachat4/model.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace strata::gigachat4 {
namespace {

constexpr std::string_view arch_prefix = "gigachat4.";

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("GigaChat4: " + message);
}

class Metadata {
public:
    explicit Metadata(const GgufFile& file) : file_(file) {
        known_.reserve(file.metadata().size());
    }

    template<class T>
    T read(std::string_view field, std::optional<T> fallback = std::nullopt) {
        const auto* value = get(field, !fallback.has_value());
        return value ? scalar<T>(*value, field) : *fallback;
    }

    template<class T>
    void layer_field(std::string_view field, std::vector<Layer>& layers, uint32_t count, T Layer::* member,
                     Layer* nextn = nullptr) {
        const auto* value = get(field, true);
        if (value->type != MetaType::ARRAY) {
            const T entry = scalar<T>(*value, field);
            for (auto& layer : layers) layer.*member = entry;
            if (nextn) nextn->*member = entry;
            return;
        }
        if (value->count != count || value->items.size() != count) {
            fail(std::string(arch_prefix) + std::string(field) + " must have " + std::to_string(count) + " entries");
        }
        for (uint32_t i = 0; i < count; ++i) {
            const T entry = scalar<T>(value->items[i], field, true);
            if (i < layers.size()) layers[i].*member = entry;
            else if (nextn && i == layers.size()) nextn->*member = entry;
        }
    }

    void reject_unknown() const {
        for (const auto& [key, value] : file_.metadata()) {
            if (key.starts_with(arch_prefix) && std::find(known_.begin(), known_.end(), &value) == known_.end()) {
                fail("unsupported metadata key '" + key + "'");
            }
        }
    }

private:
    const MetaValue* get(std::string_view field, bool required) {
        std::string key(arch_prefix);
        key.append(field);
        const auto* value = file_.get(key);
        if (value) known_.push_back(value);
        else if (required) fail("missing metadata key '" + key + "'");
        return value;
    }

    template<class T>
    static T scalar(const MetaValue& value, std::string_view field, bool array_item = false) {
        if constexpr (std::is_same_v<T, uint32_t>) {
            if ((value.type == MetaType::U32 || (array_item && value.type == MetaType::I32)) &&
                value.u <= std::numeric_limits<uint32_t>::max()) {
                return static_cast<uint32_t>(value.u);
            }
        } else if constexpr (std::is_same_v<T, bool>) {
            if (value.type == MetaType::BOOL ||
                ((value.type == MetaType::U32 || value.type == MetaType::I32) && value.u <= 1)) {
                return value.u != 0;
            }
        } else if constexpr (std::is_same_v<T, float>) {
            if (value.type == MetaType::F32 && std::isfinite(value.f)) return static_cast<float>(value.f);
        } else if constexpr (std::is_same_v<T, std::string_view>) {
            if (value.type == MetaType::STRING) return value.s;
        }
        fail("invalid metadata value for '" + std::string(arch_prefix) + std::string(field) + "'");
    }

    const GgufFile& file_;
    std::vector<const MetaValue*> known_;
};

bool is_nextn_tensor(std::string_view name, const Geometry& g) {
    if (!name.starts_with("blk.")) return false;
    name.remove_prefix(4);
    const auto dot = name.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 == name.size() || (dot > 1 && name[0] == '0')) {
        return false;
    }
    uint32_t layer = 0;
    const auto end = name.data() + dot;
    const auto parsed = std::from_chars(name.data(), end, layer);
    return parsed.ec == std::errc{} && parsed.ptr == end && layer >= g.trunk_layers && layer < g.block_count;
}

void read_layout(const GgufFile& file, Geometry& g, std::vector<Layer>& layers, Layer* nextn) {
    const auto* arch = file.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "gigachat4") {
        fail("expected general.architecture = gigachat4 in " + file.path());
    }
    if (const auto* type = file.get("general.type"); type && (type->type != MetaType::STRING || type->s != "model")) {
        fail("expected general.type = model in " + file.path());
    }

    Metadata m(file);
    g.embedding_length = m.read<uint32_t>("embedding_length");
    const auto* tokens = file.get("tokenizer.ggml.tokens");
    if (!tokens || tokens->type != MetaType::ARRAY || tokens->elem != MetaType::STRING || !tokens->count ||
        tokens->count > std::numeric_limits<int32_t>::max()) {
        fail("invalid tokenizer.ggml.tokens array");
    }
    g.vocab_size = m.read<uint32_t>("vocab_size", static_cast<uint32_t>(tokens->count));
    if (g.vocab_size != tokens->count) fail("vocab_size does not match tokenizer.ggml.tokens");
    g.context_length = m.read<uint32_t>("context_length");
    g.block_count = m.read<uint32_t>("block_count");
    g.nextn_layers = m.read<uint32_t>("nextn_predict_layers", 0);
    // Match the reference's maximum layer count; the reader retains numeric arrays at this size.
    if (g.block_count > 512 || g.nextn_layers >= g.block_count) fail("invalid block_count or nextn_predict_layers");
    if (nextn && g.nextn_layers != 1) fail("NextN requires gigachat4.nextn_predict_layers = 1");
    g.trunk_layers = g.block_count - g.nextn_layers;
    g.leading_dense_layers = m.read<uint32_t>("leading_dense_block_count");
    if (g.leading_dense_layers > g.trunk_layers) fail("leading_dense_block_count exceeds the trunk layer count");
    const auto embedding_out = m.read<uint32_t>("embedding_length_out", 0);
    if (!g.embedding_length || !g.context_length || (embedding_out && embedding_out != g.embedding_length)) {
        fail("invalid embedding or context length");
    }
    if (!m.read<bool>("attention.causal", true)) fail("non-causal attention is unsupported");
    g.norm_gate_rank = m.read<uint32_t>("norm_gate_rank");
    g.rms_norm_epsilon = m.read<float>("attention.layer_norm_rms_epsilon");
    g.final_logit_softcapping = m.read<float>("final_logit_softcapping");
    if (!g.norm_gate_rank || g.rms_norm_epsilon <= 0 || g.final_logit_softcapping < 0) {
        fail("invalid norm gate rank, RMS epsilon or logit softcap");
    }

    g.q_lora_rank = m.read<uint32_t>("attention.q_lora_rank");
    g.kv_lora_rank = m.read<uint32_t>("attention.kv_lora_rank");
    g.key_length = m.read<uint32_t>("attention.key_length");
    g.value_length = m.read<uint32_t>("attention.value_length");
    g.mla_key_length = m.read<uint32_t>("attention.key_length_mla");
    g.mla_value_length = m.read<uint32_t>("attention.value_length_mla");
    g.rope_dimensions = m.read<uint32_t>("rope.dimension_count");
    if (!g.q_lora_rank || !g.kv_lora_rank || !g.mla_value_length || !g.rope_dimensions ||
        g.rope_dimensions % 2 || g.mla_key_length <= g.rope_dimensions ||
        g.key_length != uint64_t(g.kv_lora_rank) + g.rope_dimensions || g.value_length != g.kv_lora_rank) {
        fail("invalid MLA head, LoRA or cache dimensions");
    }

    if (m.read<std::string_view>("rope.scaling.type") != "yarn") fail("only YaRN RoPE scaling is supported");
    const float rope_factor = m.read<float>("rope.scaling.factor");
    const float rope_attn_multiplier = m.read<float>("rope.scaling.attn_factor", 1.0f);
    g.rope_freq_base = m.read<float>("rope.freq_base", 10000.0f);
    g.rope_original_context_length = m.read<uint32_t>("rope.scaling.original_context_length", g.context_length);
    g.rope_ext_factor = m.read<float>("rope.scaling.yarn_ext_factor", 1.0f);
    g.rope_yarn_beta_fast = m.read<float>("rope.scaling.yarn_beta_fast", 32.0f);
    g.rope_yarn_beta_slow = m.read<float>("rope.scaling.yarn_beta_slow", 1.0f);
    g.rope_yarn_log_mul = m.read<float>("rope.scaling.yarn_log_multiplier") / 0.1f;
    if (rope_factor < 1 || rope_attn_multiplier <= 0 || g.rope_freq_base <= 1 ||
        !g.rope_original_context_length || g.rope_original_context_length > g.context_length ||
        g.rope_ext_factor != 1.0f || g.rope_yarn_beta_slow <= 0 || g.rope_yarn_beta_fast < g.rope_yarn_beta_slow) {
        fail("invalid or unsupported YaRN parameters");
    }
    g.rope_freq_scale = 1.0f / rope_factor;
    const float log_factor = std::log(1.0f / g.rope_freq_scale);
    const float correction = 1.0f + 0.1f * log_factor;
    const float log_mul_scale = 1.0f + 0.1f * g.rope_yarn_log_mul * log_factor;
    if (!std::isfinite(log_mul_scale) || log_mul_scale <= 0) fail("invalid YaRN log multiplier");
    // llama.cpp's context YaRN adjustment, then GigaChat4 graph::yarn_kq_scale().
    const float yarn_factor = g.rope_yarn_log_mul != 0 ? correction / log_mul_scale : correction;
    g.rope_attn_factor = yarn_factor * (1.0f / correction) * rope_attn_multiplier;
    const float mscale = (g.rope_attn_factor * correction) * log_mul_scale;
    g.mla_kq_scale = mscale * mscale / std::sqrt(static_cast<float>(g.mla_key_length));
    if (!(std::isfinite(g.mla_kq_scale) && g.mla_kq_scale > 0 && g.rope_attn_factor > 0)) {
        fail("invalid YaRN attention scale");
    }

    g.expert_count = m.read<uint32_t>("expert_count");
    g.expert_shared_count = m.read<uint32_t>("expert_shared_count", 1);
    g.expert_shared_ffn_length = m.read<uint32_t>("expert_shared_feed_forward_length");
    g.expert_group_count = m.read<uint32_t>("expert_group_count", 0);
    g.expert_group_used_count = m.read<uint32_t>("expert_group_used_count", 0);
    g.expert_gating_func = m.read<uint32_t>("expert_gating_func");
    g.expert_weights_scale = m.read<float>("expert_weights_scale");
    g.expert_weights_norm = m.read<bool>("expert_weights_norm", false);
    constexpr uint32_t sigmoid = 2; // GGUF expert gating function ID.
    if (!g.expert_count || !g.expert_shared_ffn_length || g.expert_weights_scale <= 0) {
        fail("invalid expert count, shared expert width or routing scale");
    }
    if (g.expert_shared_count != 1 || g.expert_group_count > 1 || g.expert_group_used_count > g.expert_group_count ||
        g.expert_gating_func != sigmoid) {
        fail("only ungrouped sigmoid routing with one shared expert is supported");
    }

    g.ssm_conv_kernel = m.read<uint32_t>("ssm.conv_kernel");
    g.ssm_state_size = m.read<uint32_t>("ssm.state_size");
    g.ssm_group_count = m.read<uint32_t>("ssm.group_count");
    g.ssm_time_step_rank = m.read<uint32_t>("ssm.time_step_rank");
    g.ssm_inner_size = m.read<uint32_t>("ssm.inner_size");
    if (g.ssm_conv_kernel < 2 || !g.ssm_state_size || !g.ssm_inner_size || !g.ssm_group_count ||
        !g.ssm_time_step_rank || g.ssm_time_step_rank % g.ssm_group_count ||
        g.ssm_inner_size != uint64_t(g.ssm_state_size) * g.ssm_time_step_rank) {
        fail("invalid recurrent SSM dimensions");
    }
    constexpr uint64_t max_index = std::numeric_limits<int32_t>::max();
    const uint64_t conv_size = g.ssm_inner_size + 2 * uint64_t(g.ssm_state_size) * g.ssm_group_count;
    if (conv_size > max_index || (g.ssm_conv_kernel - 1) * conv_size > max_index ||
        uint64_t(g.ssm_state_size) * g.ssm_inner_size > max_index) {
        fail("SSM cache dimensions exceed int32 range");
    }

    g.indexer_head_count = m.read<uint32_t>("attention.indexer.head_count");
    g.indexer_key_length = m.read<uint32_t>("attention.indexer.key_length");
    g.indexer_top_k = m.read<uint32_t>("attention.indexer.top_k");
    const bool has_indexer = g.indexer_top_k > 0;
    if (has_indexer != (g.indexer_head_count > 0) || has_indexer != (g.indexer_key_length > 0) ||
        (has_indexer && (g.indexer_key_length < g.rope_dimensions || g.indexer_key_length % 2)) ||
        uint64_t(g.indexer_head_count) * g.indexer_key_length > max_index || g.indexer_top_k > max_index) {
        fail("invalid indexer dimensions");
    }

    layers.resize(g.trunk_layers);
    m.layer_field("attention.head_count", layers, g.block_count, &Layer::heads, nextn);
    m.layer_field("attention.head_count_kv", layers, g.block_count, &Layer::kv_heads, nextn);
    m.layer_field("feed_forward_length", layers, g.block_count, &Layer::ffn_length, nextn);
    m.layer_field("expert_feed_forward_length", layers, g.block_count, &Layer::expert_ffn_length, nextn);
    m.layer_field("expert_used_count", layers, g.block_count, &Layer::experts_used, nextn);
    m.layer_field("attention.recurrent_layers", layers, g.block_count, &Layer::recurrent);
    m.layer_field("attention.indexer.types", layers, g.trunk_layers, &Layer::indexer);
    m.layer_field("swiglu_clamp_exp", layers, g.block_count, &Layer::swiglu_clamp_exp, nextn);
    m.layer_field("swiglu_clamp_shexp", layers, g.block_count, &Layer::swiglu_clamp_shexp, nextn);
    m.reject_unknown();

    bool saw_recurrent = false;
    bool saw_mla = false;
    for (uint32_t i = 0; i < g.trunk_layers; ++i) {
        auto& layer = layers[i];
        layer.dense = i < g.leading_dense_layers;
        saw_recurrent |= layer.recurrent;
        saw_mla |= !layer.recurrent;
        if ((!layer.recurrent && (!layer.heads || layer.kv_heads != 1 ||
                uint64_t(layer.heads) * std::max(g.mla_key_length, g.mla_value_length) > max_index)) ||
            (layer.indexer && (layer.recurrent || !has_indexer))) {
            fail("invalid MLA or indexer configuration at block " + std::to_string(i));
        }
        // The reference registers common FFN widths even when metadata uses arrays.
        if ((layer.dense && (!layer.ffn_length || layer.ffn_length != layers.front().ffn_length)) ||
            (!layer.dense && (!layer.experts_used || layer.experts_used > g.expert_count ||
                !layer.expert_ffn_length || layer.expert_ffn_length != layers.front().expert_ffn_length)) ||
            layer.swiglu_clamp_exp < 0 || layer.swiglu_clamp_shexp < 0) {
            fail("invalid or unsupported FFN configuration at block " + std::to_string(i));
        }
    }
    if (!saw_recurrent || !saw_mla) fail("the trunk must contain both recurrent and MLA blocks");

    if (nextn) {
        // NextN is dense MLA regardless of the trunk's recurrent or indexer masks.
        nextn->dense = true;
        nextn->indexer = has_indexer;
        if (!nextn->heads || nextn->kv_heads != 1 ||
            uint64_t(nextn->heads) * std::max(g.mla_key_length, g.mla_value_length) > max_index) {
            fail("invalid MLA configuration at NextN block " + std::to_string(g.trunk_layers));
        }
        // The reference registers dense FFN tensors using the model's common width.
        if (!nextn->ffn_length || nextn->ffn_length != layers.front().ffn_length ||
            nextn->swiglu_clamp_exp < 0 || nextn->swiglu_clamp_shexp < 0) {
            fail("invalid or unsupported FFN configuration at NextN block " + std::to_string(g.trunk_layers));
        }
    }
}

// GGUF type IDs supported by the native graph. MLA K_B has 128-wide rows,
// which do not fit the 256-element K and routed IQ blocks.
enum class Format { F32, Matrix, MlaKey, Routed };

bool allowed_type(uint32_t type, Format format) {
    using enum quant::Type;
    const auto kind = static_cast<quant::Type>(type);
    switch (format) {
        case Format::F32:    return kind == F32;
        case Format::Matrix: return kind == Q4_K || kind == Q6_K;
        case Format::MlaKey: return kind == Q5_0 || kind == Q8_0;
        case Format::Routed:
            return kind == IQ1_S || kind == IQ2_XXS || kind == IQ2_XS || kind == IQ2_S ||
                   kind == IQ3_XXS || kind == Q3_K || kind == Q4_K || kind == Q6_K;
    }
    return false;
}

class TensorResolver {
public:
    TensorResolver(const GgufModel& gguf, std::vector<Tensor>& tensors, const char* section)
        : gguf_(gguf), tensors_(tensors), section_(section) {}

    bool add(const std::string& name, std::initializer_list<uint64_t> shape, Format format = Format::Matrix,
             int layer = -1, bool expert = false, bool optional = false) {
        size_t shard_index = 0;
        const auto* info = gguf_.find(name, &shard_index);
        if (!info) {
            if (optional) return false;
            missing(name);
        }
        if (!std::equal(shape.begin(), shape.end(), info->shape.begin(), info->shape.end())) {
            fail("wrong shape for tensor '" + name + "'");
        }
        if (!allowed_type(info->type, format)) {
            fail("unsupported type " + std::to_string(info->type) + " (" + info->type_name() + ") for tensor '" + name + "'");
        }
        const auto& shard = gguf_.shard(shard_index);
        const uint64_t bytes = tensor_payload_bytes(*info);
        const uint64_t available = shard.file_size() - shard.data_start();
        if (!bytes || info->offset % shard.alignment() || info->offset > available || bytes > available - info->offset) {
            fail("invalid payload bounds or block geometry for tensor '" + name + "' in " + shard.path());
        }
        tensors_.push_back({info, shard.tensor_data(*info), bytes, shard_index, layer, expert});
        return true;
    }

    void norm(const std::string& stem, uint64_t width, uint64_t rank, int layer = -1, bool optional = false) {
        const bool weight = add(stem + ".weight", {width}, Format::F32, layer, false, optional);
        const bool gates_optional = optional && !weight;
        const bool up = add(stem + "_gate_up.weight", {width, rank}, Format::F32, layer, false, gates_optional);
        const bool down = add(stem + "_gate_down.weight", {rank, width}, Format::F32, layer, false, gates_optional);
        if (!weight && (up || down)) missing(stem + ".weight");
    }

private:
    [[noreturn]] void missing(const std::string& name) const {
        fail("missing " + std::string(section_) + " tensor '" + name + "'");
    }

    const GgufModel& gguf_;
    std::vector<Tensor>& tensors_;
    const char* section_;
};

} // namespace

Model::Model(const std::string& path, bool load_nextn) : gguf_(gguf_split_paths(path)) {
    read_layout(gguf_.meta(), geometry_, layers_, load_nextn ? &nextn_layer_ : nullptr);
    const auto& g = geometry_;
    size_t trunk_count = 0;
    size_t nextn_count = 0;
    for (size_t s = 0; s < gguf_.size(); ++s) {
        const auto& shard = gguf_.shard(s);
        const auto* alignment = shard.get("general.alignment");
        const uint64_t align = shard.alignment();
        if ((alignment && (alignment->type != MetaType::U32 || !alignment->u)) || !align || (align & (align - 1))) {
            fail("invalid general.alignment in " + shard.path());
        }
        for (const auto& [key, value] : shard.metadata()) {
            if (key.starts_with("prism.hadamard.") || key.starts_with("adapter.")) {
                fail("unsupported metadata key '" + key + "'");
            }
        }
        for (const auto& info : shard.tensors()) {
            if (is_nextn_tensor(info.name, g)) ++nextn_count;
            else ++trunk_count;
        }
    }
    tensors_.reserve(trunk_count);

    TensorResolver resolver(gguf_, tensors_, "trunk");
    const uint64_t embd = g.embedding_length;
    const uint64_t rank = g.norm_gate_rank;
    resolver.add("token_embd.weight", {embd, g.vocab_size});
    resolver.norm("output_norm", embd, rank);
    output_tied_ = !resolver.add("output.weight", {embd, g.vocab_size}, Format::Matrix, -1, false, true);

    const uint64_t conv_size = g.ssm_inner_size + 2 * uint64_t(g.ssm_state_size) * g.ssm_group_count;
    const uint64_t q_lora = g.q_lora_rank;
    const uint64_t kv_lora = g.kv_lora_rank;
    const uint64_t n_expert = g.expert_count;
    const uint64_t n_shared_ff = g.expert_shared_ffn_length;
    const auto resolve_block = [&](TensorResolver& block_resolver, uint32_t i, const Layer& layer, bool nextn) {
        const std::string prefix = "blk." + std::to_string(i) + '.';
        const auto add = [&](const char* name, std::initializer_list<uint64_t> shape, Format format = Format::Matrix,
                             bool expert = false, bool optional = false) {
            block_resolver.add(prefix + name, shape, format, static_cast<int>(i), expert, optional);
        };
        const auto norm = [&](const char* name, uint64_t width, bool optional = false) {
            block_resolver.norm(prefix + name, width, rank, static_cast<int>(i), optional);
        };
        norm("attn_norm", embd);
        norm("post_attention_norm", embd);
        norm("ffn_norm", embd);
        norm("post_ffw_norm", embd);

        if (layer.recurrent) {
            add("attn_qkv.weight", {embd, conv_size});
            add("attn_gate.weight", {embd, g.ssm_inner_size});
            add("ssm_conv1d.weight", {g.ssm_conv_kernel, conv_size}, Format::F32);
            add("ssm_dt.bias", {g.ssm_time_step_rank}, Format::F32);
            add("ssm_a", {g.ssm_time_step_rank}, Format::F32);
            add("ssm_beta.weight", {embd, g.ssm_time_step_rank});
            add("ssm_alpha.weight", {embd, g.ssm_time_step_rank});
            add("ssm_norm.weight", {g.ssm_state_size}, Format::F32);
            add("ssm_out.weight", {g.ssm_inner_size, embd});
        } else {
            const uint64_t heads = layer.heads;
            const uint64_t value_width = heads * g.mla_value_length;
            add("attn_q_a.weight", {embd, q_lora});
            norm("attn_q_a_norm", q_lora);
            add("attn_q_b.weight", {q_lora, heads * g.mla_key_length});
            add("attn_kv_a_mqa.weight", {embd, g.key_length});
            norm("attn_kv_a_norm", kv_lora);
            add("attn_k_b.weight", {g.mla_key_length - g.rope_dimensions, kv_lora, heads}, Format::MlaKey);
            add("attn_v_b.weight", {kv_lora, g.mla_value_length, heads});
            add("attn_output.weight", {value_width, embd});
            add("attn_gate.weight", {embd, value_width});
            if (layer.indexer) {
                const uint64_t idx_heads = g.indexer_head_count;
                const uint64_t idx_dim = g.indexer_key_length;
                add("indexer.attn_q_b.weight", {q_lora, idx_heads * idx_dim});
                add("indexer.attn_k.weight", {embd, idx_dim});
                add("indexer.k_norm.weight", {idx_dim}, Format::F32);
                add("indexer.proj.weight", {embd, idx_heads});
            }
        }

        if (layer.dense) {
            add("ffn_gate.weight", {embd, layer.ffn_length});
            add("ffn_up.weight", {embd, layer.ffn_length});
            add("ffn_down.weight", {layer.ffn_length, embd});
        } else {
            const uint64_t n_ff = layer.expert_ffn_length;
            add("ffn_gate_inp.weight", {embd, n_expert}, Format::F32);
            add("exp_probs_b.bias", {n_expert}, Format::F32);
            add("ffn_gate_exps.weight", {embd, n_ff, n_expert}, Format::Routed, true);
            add("ffn_up_exps.weight", {embd, n_ff, n_expert}, Format::Routed, true);
            add("ffn_down_exps.weight", {n_ff, embd, n_expert}, Format::Routed, true);
            add("ffn_gate_shexp.weight", {embd, n_shared_ff});
            add("ffn_up_shexp.weight", {embd, n_shared_ff});
            add("ffn_down_shexp.weight", {n_shared_ff, embd});
        }

        if (nextn) {
            add("nextn.eh_proj.weight", {2 * embd, embd});
            norm("nextn.enorm", embd);
            norm("nextn.hnorm", embd);
            add("nextn.embed_tokens.weight", {embd, g.vocab_size}, Format::Matrix, false, true);
            add("nextn.shared_head_head.weight", {embd, g.vocab_size}, Format::Matrix, false, true);
            norm("nextn.shared_head_norm", embd, true);
        }
    };
    for (uint32_t i = 0; i < g.trunk_layers; ++i) resolve_block(resolver, i, layers_[i], false);
    if (load_nextn) {
        nextn_tensors_.reserve(nextn_count);
        TensorResolver nextn_resolver(gguf_, nextn_tensors_, "NextN");
        resolve_block(nextn_resolver, g.trunk_layers, nextn_layer_, true);
    }

    // Expected names are distinct, so a larger directory has an unsupported scale, variant or weight.
    const auto check_count = [&](std::span<const Tensor> tensors, size_t count, bool nextn) {
        if (count == tensors.size()) return;
        const std::string section = nextn ? "NextN" : "trunk";
        for (size_t s = 0; s < gguf_.size(); ++s) {
            for (const auto& info : gguf_.shard(s).tensors()) {
                if (is_nextn_tensor(info.name, g) == nextn && std::none_of(tensors.begin(), tensors.end(),
                        [&](const Tensor& tensor) { return tensor.info == &info; })) {
                    fail("unsupported " + section + " tensor '" + info.name + "'");
                }
            }
        }
        fail(section + " tensor count does not match the model layout");
    };
    check_count(tensors_, trunk_count, false);
    if (load_nextn) check_count(nextn_tensors_, nextn_count, true);

    const auto file_order = [](const Tensor& a, const Tensor& b) {
        return a.shard != b.shard ? a.shard < b.shard : a.info->offset < b.info->offset;
    };
    std::sort(tensors_.begin(), tensors_.end(), file_order);
    if (load_nextn) std::sort(nextn_tensors_.begin(), nextn_tensors_.end(), file_order);

    const Tensor* prev = nullptr;
    const auto check_overlap = [&](const Tensor& cur) {
        if (prev && cur.shard == prev->shard && cur.info->offset - prev->info->offset < prev->bytes) {
            const std::string kind = load_nextn ? "tensors" : "trunk tensors";
            fail("overlapping " + kind + " '" + prev->info->name + "' and '" + cur.info->name + "'");
        }
        prev = &cur;
    };
    // Check adjacent offsets across the two sorted lists without merging or copying the views.
    auto nextn = nextn_tensors_.begin();
    for (const auto& tensor : tensors_) {
        while (nextn != nextn_tensors_.end() && file_order(*nextn, tensor)) check_overlap(*nextn++);
        check_overlap(tensor);
    }
    while (nextn != nextn_tensors_.end()) check_overlap(*nextn++);
}

const Layer& Model::nextn_layer() const {
    if (nextn_tensors_.empty()) fail("NextN block was not loaded");
    return nextn_layer_;
}

} // namespace strata::gigachat4
