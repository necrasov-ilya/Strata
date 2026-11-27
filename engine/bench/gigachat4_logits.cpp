// Build against the pinned llama.cpp reference, not the Strata inference executable.
#include "fit.h"
#include "llama.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int positive(std::string_view text) {
    int value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value <= 0) {
        throw std::runtime_error("invalid positive integer: " + std::string(text));
    }
    return value;
}

struct BackendLifetime {
    BackendLifetime() { llama_backend_init(); }
    ~BackendLifetime() { llama_backend_free(); }
};

int run(int argc, char ** argv) {
    if (argc < 6) {
        std::cerr << "usage: gigachat4-logits MODEL.gguf PROMPT.i32 CTX OUTPUT_PREFIX LENGTH [LENGTH ...]\n";
        return 2;
    }
    static_assert(std::endian::native == std::endian::little);
    const int capacity = positive(argv[3]);
    std::vector<int> checkpoints;
    for (int i = 5; i < argc; ++i) {
        checkpoints.push_back(positive(argv[i]));
        if (checkpoints.back() > capacity || (i > 5 && checkpoints.back() <= checkpoints[checkpoints.size() - 2])) {
            throw std::runtime_error("checkpoints must be strictly ascending within context capacity");
        }
    }
    std::vector<llama_token> tokens(checkpoints.back());
    std::ifstream in(argv[2], std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(tokens.data()), tokens.size() * sizeof(llama_token))) {
        throw std::runtime_error("token fixture shorter than final checkpoint");
    }

    const BackendLifetime backend;
    auto mp = llama_model_default_params();
    mp.load_mtp = false;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    auto cp = llama_context_default_params();
    cp.n_ctx = capacity;
    cp.n_batch = 256;
    cp.n_ubatch = 256;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 12;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    const auto devices = llama_max_devices();
    std::vector<float> split(devices);
    std::vector<size_t> margins(devices, 1024u << 20);
    std::vector<llama_model_tensor_buft_override> overrides(llama_max_tensor_buft_overrides());
    if (common_fit_params({argv[1]}, &mp, &cp, split.data(), overrides.data(), margins.data(), capacity,
                          nullptr, GGML_LOG_LEVEL_WARN) != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
        throw std::runtime_error("reference model does not fit with selected context");
    }
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) throw std::runtime_error("reference could not load the model");
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) throw std::runtime_error("reference could not create a context");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    if (std::any_of(tokens.begin(), tokens.end(), [vocab](llama_token id) { return id < 0 || id >= vocab; })) {
        throw std::runtime_error("token fixture contains invalid IDs");
    }
    int position = 0;
    for (const int end : checkpoints) {
        while (position < end) {
            const int n = std::min(end - position, static_cast<int>(cp.n_batch));
            if (llama_decode(ctx.get(), llama_batch_get_one(tokens.data() + position, n)) != 0) {
                throw std::runtime_error("reference decode failed at " + std::to_string(position));
            }
            position += n;
        }
        const auto * logits = llama_get_logits_ith(ctx.get(), -1);
        std::ofstream out(std::string(argv[4]) + '-' + std::to_string(end) + ".f32", std::ios::binary);
        if (!logits || !out.write(reinterpret_cast<const char *>(logits), size_t(vocab) * sizeof(float))) {
            throw std::runtime_error("could not write logits at " + std::to_string(end));
        }
    }
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
