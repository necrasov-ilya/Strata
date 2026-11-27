#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"

namespace strata::gigachat4 {

struct Geometry {
    uint32_t embedding_length = 0;
    uint32_t vocab_size = 0;
    uint32_t context_length = 0;
    uint32_t block_count = 0;
    uint32_t nextn_layers = 0;
    uint32_t trunk_layers = 0;
    uint32_t leading_dense_layers = 0;
    uint32_t norm_gate_rank = 0;
    uint32_t q_lora_rank = 0;
    uint32_t kv_lora_rank = 0;
    uint32_t key_length = 0;
    uint32_t value_length = 0;
    uint32_t mla_key_length = 0;
    uint32_t mla_value_length = 0;
    uint32_t rope_dimensions = 0;
    uint32_t rope_original_context_length = 0;
    uint32_t expert_count = 0;
    uint32_t expert_shared_count = 0;
    uint32_t expert_shared_ffn_length = 0;
    uint32_t expert_group_count = 0;
    uint32_t expert_group_used_count = 0;
    uint32_t expert_gating_func = 0;
    uint32_t ssm_conv_kernel = 0;
    uint32_t ssm_state_size = 0;
    uint32_t ssm_group_count = 0;
    uint32_t ssm_time_step_rank = 0;
    uint32_t ssm_inner_size = 0;
    uint32_t indexer_head_count = 0;
    uint32_t indexer_key_length = 0;
    uint32_t indexer_top_k = 0;
    float rms_norm_epsilon = 0;
    float final_logit_softcapping = 0;
    float expert_weights_scale = 0;
    bool expert_weights_norm = false;
    float rope_freq_base = 0;
    float rope_freq_scale = 0;
    float rope_attn_factor = 0; // Effective YaRN factor passed to the RoPE op, not the raw GGUF multiplier.
    float rope_ext_factor = 0;
    float rope_yarn_beta_fast = 0;
    float rope_yarn_beta_slow = 0;
    float rope_yarn_log_mul = 0; // After undoing the converter's 0.1 factor.
    float mla_kq_scale = 0;
};

struct Layer {
    bool recurrent = false;
    bool indexer = false;
    bool dense = false;
    uint32_t heads = 0;
    uint32_t kv_heads = 0;
    uint32_t ffn_length = 0;
    uint32_t expert_ffn_length = 0;
    uint32_t experts_used = 0;
    float swiglu_clamp_exp = 0;
    float swiglu_clamp_shexp = 0;
};

struct Tensor {
    const TensorInfo* info;
    const uint8_t* data;
    uint64_t bytes;
    size_t shard;
    int layer;          // -1 for model-wide tensors.
    bool routed_expert; // Only gate, up and down expert slabs; not router or shared-expert weights.
};

class Model {
public:
    explicit Model(const std::string& path, bool load_nextn = false);
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) = delete;
    Model& operator=(Model&&) = delete;

    const Geometry& geometry() const { return geometry_; }
    const std::vector<Layer>& layers() const { return layers_; }
    // Views into this Model's GGUF mappings, valid for its lifetime. NextN weights are not included.
    const std::vector<Tensor>& tensors() const { return tensors_; }
    // Empty unless opted in; absent optional weights use the corresponding trunk views.
    std::span<const Tensor> nextn_tensors() const { return nextn_tensors_; }
    // Throws if the NextN block was not loaded.
    const Layer& nextn_layer() const;
    const GgufModel& gguf() const { return gguf_; }
    // When true the graph uses token_embd.weight in place of output.weight; there is no duplicate view.
    bool output_tied() const { return output_tied_; }

private:
    GgufModel gguf_;
    Geometry geometry_;
    std::vector<Layer> layers_;
    std::vector<Tensor> tensors_;
    Layer nextn_layer_;
    std::vector<Tensor> nextn_tensors_;
    bool output_tied_ = false;
};

} // namespace strata::gigachat4
