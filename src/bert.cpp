#include "bert.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "ggml_ops.h"
#include "ggml_graph_ops.h"
#include "nn_util.h"

namespace sbv2 {

namespace {

int make_log_bucket_position(int relative_pos, int bucket_size, int max_position) {
    if (bucket_size <= 0 || max_position <= 0) return relative_pos;
    const int sign = (relative_pos > 0) - (relative_pos < 0);
    const int mid = bucket_size / 2;
    const int abs_pos = (relative_pos < mid && relative_pos > -mid) ? mid - 1 : std::abs(relative_pos);
    const double ratio = std::log(static_cast<double>(abs_pos) / mid) /
                         std::log(static_cast<double>(max_position - 1) / mid);
    const int log_pos = static_cast<int>(std::ceil(ratio * (mid - 1))) + mid;
    return abs_pos <= mid ? relative_pos : log_pos * sign;
}

std::vector<float> embedding_lookup(const ggml_tensor* weight, const std::vector<int>& ids,
                                    int hidden) {
    if (weight->ne[0] != hidden) throw std::runtime_error("embedding hidden size mismatch");
    std::vector<float> out(ids.size() * static_cast<size_t>(hidden));
    for (size_t t = 0; t < ids.size(); ++t) {
        const int id = ids[t];
        if (id < 0 || id >= weight->ne[1]) {
            throw std::runtime_error("token id out of range");
        }
        const size_t base = static_cast<size_t>(id) * hidden;
        float* dst = out.data() + t * static_cast<size_t>(hidden);
        if (weight->type == GGML_TYPE_F32) {
            const float* src = static_cast<const float*>(weight->data) + base;
            std::memcpy(dst, src, static_cast<size_t>(hidden) * sizeof(float));
        } else if (weight->type == GGML_TYPE_F16) {
            const auto* src = static_cast<const ggml_fp16_t*>(weight->data) + base;
            for (int c = 0; c < hidden; ++c) dst[c] = ggml_fp16_to_fp32(src[c]);
        } else {
            throw std::runtime_error("unsupported embedding type");
        }
    }
    return out;
}

void gelu_inplace(std::vector<float>& x) {
    for (float& v : x) v = gelu_exact(v);
}

std::string get_optional_str(const GgufModel& m, const std::string& key, const std::string& def) {
    return m.has(key) ? m.get_str(key) : def;
}

}  // namespace

void BertModel::load(const std::string& gguf_path) {
    gguf_.load(gguf_path);
    finish_load();
}

void BertModel::load_from_buffer(const void* data, size_t size) {
    gguf_.load_from_buffer(data, size);
    finish_load();
}

void BertModel::finish_load() {
    if (gguf_.get_str("general.architecture") != "deberta-v2") {
        throw std::runtime_error("BERT GGUF is not a deberta-v2 model");
    }
    config_.hidden_size = static_cast<int>(gguf_.get_u32("bert.hidden_size", 1024));
    config_.num_heads = static_cast<int>(gguf_.get_u32("bert.num_attention_heads", 16));
    config_.head_size = static_cast<int>(gguf_.get_u32("bert.attention_head_size", 64));
    config_.num_layers = static_cast<int>(gguf_.get_u32("bert.num_hidden_layers", 24));
    config_.num_layers_used = static_cast<int>(gguf_.get_u32("bert.num_layers_used", config_.num_layers - 2));
    config_.intermediate_size = static_cast<int>(gguf_.get_u32("bert.intermediate_size", 4096));
    config_.max_position_embeddings = static_cast<int>(gguf_.get_u32("bert.max_position_embeddings", 512));
    config_.max_relative_positions = static_cast<int>(gguf_.get_u32("bert.max_relative_positions", 512));
    config_.position_buckets = static_cast<int>(gguf_.get_i32("bert.position_buckets", 256));
    config_.pos_ebd_size = static_cast<int>(gguf_.get_u32("bert.pos_ebd_size", 512));
    config_.conv_kernel_size = static_cast<int>(gguf_.get_u32("bert.conv_kernel_size", 0));
    config_.layer_norm_eps = gguf_.get_f32("bert.layer_norm_eps", 1e-7f);
    config_.relative_attention = gguf_.get_bool("bert.relative_attention", true);
    config_.share_att_key = gguf_.get_bool("bert.share_att_key", true);
    const std::string pos_att = get_optional_str(gguf_, "bert.pos_att_type", "p2c|c2p");
    config_.use_c2p = pos_att.find("c2p") != std::string::npos;
    config_.use_p2c = pos_att.find("p2c") != std::string::npos;
    const std::string norm_rel = get_optional_str(gguf_, "bert.norm_rel_ebd", "layer_norm");
    config_.norm_rel_ebd = norm_rel.find("layer_norm") != std::string::npos;
    config_.pad_id = static_cast<int>(gguf_.get_u32("bert.pad_token_id", 0));
    config_.cls_id = static_cast<int>(gguf_.get_u32("bert.cls_token_id", 1));
    config_.sep_id = static_cast<int>(gguf_.get_u32("bert.sep_token_id", 2));
    config_.unk_id = static_cast<int>(gguf_.get_u32("bert.unk_token_id", 3));
    config_.do_lower_case = gguf_.get_bool("bert.do_lower_case", false);

    auto vocab = gguf_.get_str_array("bert.vocab");
    if (vocab.empty()) {
        throw std::runtime_error("BERT GGUF has no vocabulary");
    }
    tokenizer_.load(vocab, config_.pad_id, config_.cls_id, config_.sep_id, config_.unk_id,
                    config_.do_lower_case);
}

std::vector<float> BertModel::forward(const std::vector<int>& token_ids, int n_threads) const {
    const BertConfig& cfg = config_;
    const int H = cfg.hidden_size;
    const int T = static_cast<int>(token_ids.size());
    if (T <= 0) return {};
    if (T > cfg.max_position_embeddings) {
        throw std::runtime_error("input too long for BERT model");
    }

    GgmlOps ops(n_threads);

    // Embeddings: word embedding + LayerNorm (no position embedding because
    // position_biased_input=false, no token-type embedding).
    ggml_tensor* word_emb = gguf_.tensor("embeddings.word_embeddings.weight");
    std::vector<float> x = embedding_lookup(word_emb, token_ids, H);
    layernorm_rows(x.data(), T, H, gguf_.tensor("embeddings.LayerNorm.weight"),
                   gguf_.tensor("embeddings.LayerNorm.bias"), cfg.layer_norm_eps);
    const std::vector<float> embedding_output = x;

    // Relative embeddings are shared by all layers, with one LayerNorm.
    ggml_tensor* rel_emb_w = gguf_.tensor("encoder.rel_embeddings.weight");
    const int rel_rows = static_cast<int>(rel_emb_w->ne[1]);
    std::vector<float> rel = tensor_to_f32(rel_emb_w);
    if (cfg.norm_rel_ebd) {
        layernorm_rows(rel.data(), rel_rows, H, gguf_.tensor("encoder.LayerNorm.weight"),
                       gguf_.tensor("encoder.LayerNorm.bias"), cfg.layer_norm_eps);
    }
    const int att_span = cfg.position_buckets > 0 ? cfg.position_buckets : cfg.max_relative_positions;
    const int pos_len = std::min(att_span * 2, rel_rows);

    // Relative position matrix [T, T].
    std::vector<int> rel_pos(static_cast<size_t>(T) * T);
    for (int i = 0; i < T; ++i) {
        for (int j = 0; j < T; ++j) {
            int r = i - j;
            if (cfg.relative_attention) {
                r = make_log_bucket_position(r, cfg.position_buckets, cfg.max_relative_positions);
            }
            rel_pos[static_cast<size_t>(i) * T + j] = r;
        }
    }

    const float scale_factor = 1.0f + (cfg.use_c2p ? 1.0f : 0.0f) + (cfg.use_p2c ? 1.0f : 0.0f);
    const float scale = std::sqrt(static_cast<float>(cfg.head_size) * scale_factor);
    const int heads = cfg.num_heads;
    const int d = cfg.head_size;
    const std::vector<float> rel_slice(rel.begin(), rel.begin() + static_cast<size_t>(pos_len) * H);

    for (int layer = 0; layer < cfg.num_layers_used; ++layer) {
        const std::string prefix = "encoder.layer." + std::to_string(layer) + ".";
        auto* wq = gguf_.tensor(prefix + "attention.self.query_proj.weight");
        auto* bq = gguf_.tensor(prefix + "attention.self.query_proj.bias");
        auto* wk = gguf_.tensor(prefix + "attention.self.key_proj.weight");
        auto* bk = gguf_.tensor(prefix + "attention.self.key_proj.bias");
        auto* wv = gguf_.tensor(prefix + "attention.self.value_proj.weight");
        auto* bv = gguf_.tensor(prefix + "attention.self.value_proj.bias");

        ggml_tensor* wq_pos = wq;
        ggml_tensor* bq_pos = bq;
        ggml_tensor* wk_pos = wk;
        ggml_tensor* bk_pos = bk;
        if (!cfg.share_att_key) {
            wq_pos = gguf_.tensor(prefix + "attention.self.pos_query_proj.weight");
            bq_pos = gguf_.tensor(prefix + "attention.self.pos_query_proj.bias");
            wk_pos = gguf_.tensor(prefix + "attention.self.pos_key_proj.weight");
            bk_pos = gguf_.tensor(prefix + "attention.self.pos_key_proj.bias");
        }
        std::vector<float> Q(static_cast<size_t>(T) * H);
        std::vector<float> K(static_cast<size_t>(T) * H);
        std::vector<float> V(static_cast<size_t>(T) * H);
        std::vector<float> Qpos(static_cast<size_t>(pos_len) * H);
        std::vector<float> Kpos(static_cast<size_t>(pos_len) * H);
        {
            GraphRunner run(ops);
            ggml_context* gctx = run.ctx();
            ggml_tensor* x_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, H, T);
            ggml_tensor* rel_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, H, pos_len);
            ggml_tensor* qt = graph_linear(gctx, wq, bq, x_t);
            ggml_tensor* kt = graph_linear(gctx, wk, bk, x_t);
            ggml_tensor* vt = graph_linear(gctx, wv, bv, x_t);
            ggml_tensor* qpt = graph_linear(gctx, wq_pos, bq_pos, rel_t);
            ggml_tensor* kpt = graph_linear(gctx, wk_pos, bk_pos, rel_t);
            run.build(qt);
            run.build(kt);
            run.build(vt);
            run.build(qpt);
            run.build(kpt);
            run.alloc();
            ggml_backend_tensor_set(x_t, x.data(), 0, x.size() * sizeof(float));
            ggml_backend_tensor_set(rel_t, rel_slice.data(), 0, rel_slice.size() * sizeof(float));
            run.compute();
            ggml_backend_tensor_get(qt, Q.data(), 0, Q.size() * sizeof(float));
            ggml_backend_tensor_get(kt, K.data(), 0, K.size() * sizeof(float));
            ggml_backend_tensor_get(vt, V.data(), 0, V.size() * sizeof(float));
            ggml_backend_tensor_get(qpt, Qpos.data(), 0, Qpos.size() * sizeof(float));
            ggml_backend_tensor_get(kpt, Kpos.data(), 0, Kpos.size() * sizeof(float));
        }

        std::vector<float> attn(static_cast<size_t>(T) * H);
        std::vector<float> scores(static_cast<size_t>(T));
        for (int h = 0; h < heads; ++h) {
            const int off = h * d;
            for (int i = 0; i < T; ++i) {
                const float* qi = &Q[static_cast<size_t>(i) * H + off];
                for (int j = 0; j < T; ++j) {
                    const float* kj = &K[static_cast<size_t>(j) * H + off];
                    float s = 0.0f;
                    for (int c = 0; c < d; ++c) s += qi[c] * kj[c];
                    const int r = rel_pos[static_cast<size_t>(i) * T + j];
                    if (cfg.use_c2p) {
                        const int idx = std::clamp(r + att_span, 0, att_span * 2 - 1);
                        const float* kp = &Kpos[static_cast<size_t>(idx) * H + off];
                        for (int c = 0; c < d; ++c) s += qi[c] * kp[c];
                    }
                    if (cfg.use_p2c) {
                        // After the transpose in HF's p2c branch, the relative
                        // index is evaluated for (query, key) as q - k, the
                        // same sign as the c2p branch.
                        const int idx = std::clamp(r + att_span, 0, att_span * 2 - 1);
                        const float* qp = &Qpos[static_cast<size_t>(idx) * H + off];
                        for (int c = 0; c < d; ++c) s += kj[c] * qp[c];
                    }
                    scores[j] = s / scale;
                }
                softmax_inplace(scores.data(), T);
                float* oi = &attn[static_cast<size_t>(i) * H + off];
                for (int c = 0; c < d; ++c) oi[c] = 0.0f;
                for (int j = 0; j < T; ++j) {
                    const float* vj = &V[static_cast<size_t>(j) * H + off];
                    const float p = scores[j];
                    for (int c = 0; c < d; ++c) oi[c] += p * vj[c];
                }
            }
        }

        std::vector<float> layer_out(static_cast<size_t>(T) * H);
        {
            GraphRunner run(ops);
            ggml_context* gctx = run.ctx();
            ggml_tensor* attn_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, H, T);
            ggml_tensor* x_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, H, T);
            ggml_tensor* attn_dense = graph_linear(
                gctx, gguf_.tensor(prefix + "attention.output.dense.weight"),
                gguf_.tensor(prefix + "attention.output.dense.bias"), attn_t);
            ggml_tensor* h = ggml_add(gctx, attn_dense, x_t);
            h = graph_layernorm(gctx, h,
                                gguf_.tensor(prefix + "attention.output.LayerNorm.weight"),
                                gguf_.tensor(prefix + "attention.output.LayerNorm.bias"),
                                cfg.layer_norm_eps);
            ggml_tensor* inter = graph_linear(
                gctx, gguf_.tensor(prefix + "intermediate.dense.weight"),
                gguf_.tensor(prefix + "intermediate.dense.bias"), h);
            inter = ggml_gelu_erf(gctx, inter);
            ggml_tensor* out = graph_linear(
                gctx, gguf_.tensor(prefix + "output.dense.weight"),
                gguf_.tensor(prefix + "output.dense.bias"), inter);
            out = ggml_add(gctx, out, h);
            out = graph_layernorm(gctx, out,
                                  gguf_.tensor(prefix + "output.LayerNorm.weight"),
                                  gguf_.tensor(prefix + "output.LayerNorm.bias"),
                                  cfg.layer_norm_eps);
            run.build(out);
            run.alloc();
            ggml_backend_tensor_set(attn_t, attn.data(), 0, attn.size() * sizeof(float));
            ggml_backend_tensor_set(x_t, x.data(), 0, x.size() * sizeof(float));
            run.compute();
            ggml_backend_tensor_get(out, layer_out.data(), 0, layer_out.size() * sizeof(float));
        }

        if (layer == 0 && cfg.conv_kernel_size > 0) {
            // DeBERTa-v2 enhanced mask decoder conv on the embedding output.
            auto* conv_w = gguf_.tensor("encoder.conv.conv.weight");
            auto* conv_b = gguf_.tensor("encoder.conv.conv.bias");
            const int k = cfg.conv_kernel_size;
            auto conv_out = ops.conv1d(conv_w, conv_b, embedding_output, T, H, H, k, 1, (k - 1) / 2, 1);
            gelu_inplace(conv_out);
            for (int i = 0; i < T * H; ++i) layer_out[i] += conv_out[i];
            layernorm_rows(layer_out.data(), T, H,
                           gguf_.tensor("encoder.conv.LayerNorm.weight"),
                           gguf_.tensor("encoder.conv.LayerNorm.bias"),
                           cfg.layer_norm_eps);
        }
        x = std::move(layer_out);
    }
    return x;
}

std::vector<float> BertModel::extract_phone_features(const std::vector<int>& token_ids,
                                                     const std::vector<int>& word2ph,
                                                     int n_threads) const {
    if (token_ids.size() != word2ph.size()) {
        throw std::runtime_error("BERT token count does not match word2ph length");
    }
    const int H = config_.hidden_size;
    const auto hidden = forward(token_ids, n_threads);
    std::vector<float> out;
    size_t total = 0;
    for (int n : word2ph) total += static_cast<size_t>(std::max(0, n));
    out.reserve(total * H);
    for (size_t t = 0; t < word2ph.size(); ++t) {
        const int n = word2ph[t];
        if (n < 0) throw std::runtime_error("negative word2ph");
        const float* src = hidden.data() + t * static_cast<size_t>(H);
        for (int r = 0; r < n; ++r) {
            out.insert(out.end(), src, src + H);
        }
    }
    return out;
}

}  // namespace sbv2
