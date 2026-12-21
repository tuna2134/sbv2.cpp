#pragma once

#include <memory>
#include <string>
#include <vector>

#include "gguf_model.h"
#include "tokenizer.h"

namespace sbv2 {

struct BertConfig {
    int hidden_size = 1024;
    int num_heads = 16;
    int head_size = 64;
    int num_layers = 24;
    int num_layers_used = 22;
    int intermediate_size = 4096;
    int max_position_embeddings = 512;
    int max_relative_positions = 512;
    int position_buckets = 256;
    int pos_ebd_size = 512;
    int conv_kernel_size = 0;
    float layer_norm_eps = 1e-7f;
    bool relative_attention = true;
    bool share_att_key = true;
    bool use_c2p = true;
    bool use_p2c = true;
    bool norm_rel_ebd = true;
    bool do_lower_case = false;
    int pad_id = 0;
    int cls_id = 1;
    int sep_id = 2;
    int unk_id = 3;
};

// DeBERTa-v2 feature extractor used by Style-Bert-VITS2's Japanese frontend.
class BertModel {
public:
    void load(const std::string& gguf_path);
    void load_from_buffer(const void* data, size_t size);

    const BertConfig& config() const { return config_; }
    const BertTokenizer& tokenizer() const { return tokenizer_; }
    const GgufModel& gguf() const { return gguf_; }

    // Returns [T, hidden] hidden states from hidden_states[-3].
    std::vector<float> forward(const std::vector<int>& token_ids, int n_threads = 0) const;

    // Token-level feature -> phone-level feature by repeating token i
    // word2ph[i] times.  Result is [sum(word2ph), hidden].
    std::vector<float> extract_phone_features(const std::vector<int>& token_ids,
                                              const std::vector<int>& word2ph,
                                              int n_threads = 0) const;

private:
    GgufModel gguf_;
    BertTokenizer tokenizer_;
    BertConfig config_;

    void finish_load();
};

}  // namespace sbv2
