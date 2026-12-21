#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "gguf_model.h"

namespace sbv2 {

struct VitsConfig {
    bool is_jp_extra = true;
    bool add_blank = true;
    bool use_spk_conditioned_encoder = true;
    int sample_rate = 44100;
    int hop_length = 512;
    int n_speakers = 1;
    int num_styles = 1;
    int gin_channels = 512;
    int inter_channels = 192;
    int hidden_channels = 192;
    int filter_channels = 768;
    int n_heads = 2;
    int n_layers = 6;
    int kernel_size = 3;
    int upsample_initial_channel = 512;
    int n_flow_layer = 4;
    int n_layers_trans_flow = 6;
    int flow_kernel_size = 5;
    int sdp_n_flows = 4;
    int sdp_filter_channels = 192;
    int sdp_kernel_size = 3;
    int dp_filter_channels = 256;
    int dp_kernel_size = 3;
    int cond_layer_idx = 2;
    int num_tones = 12;
    int num_languages = 3;
    int tone_start = 6;
    int language_id = 1;
    int bert_dim = 1024;
    std::vector<int> resblock_kernel_sizes;
    std::vector<int> resblock_dilation_sizes;
    std::vector<int> upsample_rates;
    std::vector<int> upsample_kernel_sizes;
    std::vector<std::string> symbols;
    std::vector<std::string> style_names;
    std::vector<std::string> speaker_names;
    std::unordered_map<std::string, int> symbol_to_id;
    std::unordered_map<std::string, int> style_to_id;
    std::unordered_map<std::string, int> speaker_to_id;
};

struct SynthesisParams {
    float sdp_ratio = 0.2f;
    float noise = 0.6f;
    float noise_scale_w = 0.8f;
    float length = 1.0f;
    int speaker_id = 0;
    unsigned int seed = 0;
};

class VitsModel {
public:
    void load(const std::string& gguf_path, int n_threads = 4);
    void load_from_buffer(const void* data, size_t size, int n_threads = 4);

    const VitsConfig& config() const { return config_; }

    std::vector<float> style_vector(int style_id, float weight = 1.0f) const;
    std::vector<float> synthesize(const std::vector<int>& phone_ids,
                                  const std::vector<int>& tone_ids,
                                  const std::vector<int>& lang_ids,
                                  const std::vector<float>& bert_features,
                                  const std::vector<float>& style_vec,
                                  const SynthesisParams& params) const;

private:
    GgufModel gguf_;
    VitsConfig config_;
    std::vector<float> style_vectors_;
    int n_threads_ = 4;

    void finish_load(int n_threads);

    const ggml_tensor* tensor(const std::string& name) const { return gguf_.tensor(name); }
    const ggml_tensor* tensor_opt(const std::string& name) const { return gguf_.tensor_opt(name); }

    std::vector<float> encoder(const std::string& prefix, int n_layers, int n_heads, int kernel_size,
                               int hidden, int filter, const std::vector<float>& x,
                               const std::vector<float>& g, bool has_g, int gin_channels) const;
    std::vector<float> ddconv(const std::string& prefix, int channels, int kernel_size,
                              int n_layers, const std::vector<float>& x,
                              const std::vector<float>* g, int T) const;
    std::vector<float> sdp_reverse(const std::vector<float>& x,
                                   const std::vector<float>& g, int T,
                                   float noise_scale, unsigned int seed) const;
    std::vector<float> dp_forward(const std::vector<float>& x,
                                  const std::vector<float>& g, int T) const;
    std::vector<float> flow_reverse(const std::vector<float>& x,
                                    const std::vector<float>& g, int T) const;
    std::vector<float> decoder(const std::vector<float>& x,
                               const std::vector<float>& g, int T) const;
    std::vector<float> vits_attention(const std::vector<float>& q,
                                      const std::vector<float>& k,
                                      const std::vector<float>& v,
                                      const ggml_tensor* rel_k,
                                      const ggml_tensor* rel_v,
                                      int T, int heads, int kdim) const;
};

}  // namespace sbv2
