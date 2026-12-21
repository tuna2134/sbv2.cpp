#include "vits.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <stdexcept>

#include "ggml_ops.h"
#include "ggml_graph_ops.h"
#include "nn_util.h"
#include "spline.h"

namespace sbv2 {

namespace {

std::vector<float> embedding_rows(const ggml_tensor* weight, const std::vector<int>& ids, int dim) {
    if (weight->ne[0] != dim) throw std::runtime_error("embedding dim mismatch");
    std::vector<float> out(ids.size() * static_cast<size_t>(dim));
    for (size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (id < 0 || id >= weight->ne[1]) throw std::runtime_error("embedding index out of range");
        const size_t base = static_cast<size_t>(id) * dim;
        float* dst = out.data() + i * static_cast<size_t>(dim);
        if (weight->type == GGML_TYPE_F32) {
            const float* src = static_cast<const float*>(weight->data) + base;
            std::memcpy(dst, src, static_cast<size_t>(dim) * sizeof(float));
        } else if (weight->type == GGML_TYPE_F16) {
            const auto* src = static_cast<const ggml_fp16_t*>(weight->data) + base;
            for (int c = 0; c < dim; ++c) dst[c] = ggml_fp16_to_fp32(src[c]);
        } else {
            throw std::runtime_error("unsupported embedding tensor type");
        }
    }
    return out;
}

std::vector<float> embedding_column(const ggml_tensor* weight, int column, int dim) {
    if (weight->ne[0] != dim) throw std::runtime_error("embedding column dim mismatch");
    if (column < 0 || column >= weight->ne[1]) throw std::runtime_error("speaker id out of range");
    std::vector<float> out(dim);
    const size_t base = static_cast<size_t>(column) * dim;
    for (int c = 0; c < dim; ++c) out[c] = tensor_get_f32(weight, base + c);
    return out;
}

std::vector<float> conv1x1(const GgmlOps& ops, const ggml_tensor* w, const ggml_tensor* b,
                           const std::vector<float>& x, int T, int cin, int cout) {
    return ops.conv1d(w, b, x, T, cin, cout, 1, 1, 0, 1);
}

void relu_inplace(std::vector<float>& x) {
    for (float& v : x) v = std::max(0.0f, v);
}

void gelu_inplace(std::vector<float>& x) {
    for (float& v : x) v = gelu_exact(v);
}

// Host [T, C] (C fastest) <-> ggml conv tensor [T, C] (T fastest).
std::vector<float> to_conv_input(const std::vector<float>& host, int T, int C) {
    std::vector<float> col(static_cast<size_t>(T) * C);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            col[static_cast<size_t>(c) * T + t] = host[static_cast<size_t>(t) * C + c];
        }
    }
    return col;
}

std::vector<float> from_conv_output(const ggml_tensor* t, int T, int C) {
    std::vector<float> col(static_cast<size_t>(T) * C);
    ggml_backend_tensor_get(t, col.data(), 0, col.size() * sizeof(float));
    std::vector<float> host(static_cast<size_t>(T) * C);
    for (int ti = 0; ti < T; ++ti) {
        for (int c = 0; c < C; ++c) {
            host[static_cast<size_t>(ti) * C + c] = col[static_cast<size_t>(c) * T + ti];
        }
    }
    return host;
}

std::vector<float> depthwise_conv1d(const ggml_tensor* w, const ggml_tensor* b,
                                    const std::vector<float>& x, int T, int channels,
                                    int kernel, int dilation, int pad) {
    const int tout = T + 2 * pad - dilation * (kernel - 1);
    std::vector<float> out(static_cast<size_t>(tout) * channels);
    const std::vector<float> wf = tensor_to_f32(w);
    const std::vector<float> bf = b ? tensor_to_f32(b) : std::vector<float>();
    for (int t = 0; t < tout; ++t) {
        for (int c = 0; c < channels; ++c) {
            float sum = bf.empty() ? 0.0f : bf[c];
            const float* wc = wf.data() + static_cast<size_t>(c) * kernel;
            for (int k = 0; k < kernel; ++k) {
                const int ti = t + k * dilation - pad;
                if (ti >= 0 && ti < T) {
                    sum += x[static_cast<size_t>(ti) * channels + c] * wc[k];
                }
            }
            out[static_cast<size_t>(t) * channels + c] = sum;
        }
    }
    return out;
}

}  // namespace

void VitsModel::load(const std::string& gguf_path, int n_threads) {
    gguf_.load(gguf_path);
    finish_load(n_threads);
}

void VitsModel::load_from_buffer(const void* data, size_t size, int n_threads) {
    gguf_.load_from_buffer(data, size);
    finish_load(n_threads);
}

void VitsModel::finish_load(int n_threads) {
    n_threads_ = n_threads > 0 ? n_threads : 4;
    if (gguf_.get_str("general.architecture") != "style-bert-vits2") {
        throw std::runtime_error("VITS GGUF has unexpected architecture");
    }
    VitsConfig& c = config_;
    c.is_jp_extra = gguf_.get_bool("sbv2.is_jp_extra", true);
    c.add_blank = gguf_.get_bool("sbv2.add_blank", true);
    c.use_spk_conditioned_encoder = gguf_.get_bool("sbv2.use_spk_conditioned_encoder", true);
    c.sample_rate = static_cast<int>(gguf_.get_u32("sbv2.sample_rate", 44100));
    c.hop_length = static_cast<int>(gguf_.get_u32("sbv2.hop_length", 512));
    c.n_speakers = static_cast<int>(gguf_.get_u32("sbv2.n_speakers", 1));
    c.num_styles = static_cast<int>(gguf_.get_u32("sbv2.num_styles", 1));
    c.gin_channels = static_cast<int>(gguf_.get_u32("sbv2.gin_channels", 512));
    c.inter_channels = static_cast<int>(gguf_.get_u32("sbv2.inter_channels", 192));
    c.hidden_channels = static_cast<int>(gguf_.get_u32("sbv2.hidden_channels", 192));
    c.filter_channels = static_cast<int>(gguf_.get_u32("sbv2.filter_channels", 768));
    c.n_heads = static_cast<int>(gguf_.get_u32("sbv2.n_heads", 2));
    c.n_layers = static_cast<int>(gguf_.get_u32("sbv2.n_layers", 6));
    c.kernel_size = static_cast<int>(gguf_.get_u32("sbv2.kernel_size", 3));
    c.upsample_initial_channel = static_cast<int>(gguf_.get_u32("sbv2.upsample_initial_channel", 512));
    c.n_flow_layer = static_cast<int>(gguf_.get_u32("sbv2.n_flow_layer", 4));
    c.n_layers_trans_flow = static_cast<int>(gguf_.get_u32("sbv2.n_layers_trans_flow", 6));
    c.flow_kernel_size = static_cast<int>(gguf_.get_u32("sbv2.flow_kernel_size", 5));
    c.sdp_n_flows = static_cast<int>(gguf_.get_u32("sbv2.sdp_n_flows", 4));
    c.sdp_filter_channels = static_cast<int>(gguf_.get_u32("sbv2.sdp_filter_channels", 192));
    c.sdp_kernel_size = static_cast<int>(gguf_.get_u32("sbv2.sdp_kernel_size", 3));
    c.dp_filter_channels = static_cast<int>(gguf_.get_u32("sbv2.dp_filter_channels", 256));
    c.dp_kernel_size = static_cast<int>(gguf_.get_u32("sbv2.dp_kernel_size", 3));
    c.cond_layer_idx = static_cast<int>(gguf_.get_u32("sbv2.cond_layer_idx", 2));
    c.num_tones = static_cast<int>(gguf_.get_u32("sbv2.num_tones", 12));
    c.num_languages = static_cast<int>(gguf_.get_u32("sbv2.num_languages", 3));
    c.tone_start = static_cast<int>(gguf_.get_u32("sbv2.tone_start", 6));
    c.language_id = static_cast<int>(gguf_.get_u32("sbv2.language_id", 1));
    c.bert_dim = static_cast<int>(gguf_.get_u32("sbv2.bert_dim", 1024));
    c.resblock_kernel_sizes = gguf_.get_i32_array("sbv2.resblock_kernel_sizes");
    c.resblock_dilation_sizes = gguf_.get_i32_array("sbv2.resblock_dilation_sizes");
    c.upsample_rates = gguf_.get_i32_array("sbv2.upsample_rates");
    c.upsample_kernel_sizes = gguf_.get_i32_array("sbv2.upsample_kernel_sizes");
    c.symbols = gguf_.get_str_array("sbv2.symbols");
    c.style_names = gguf_.get_str_array("sbv2.style_names");
    c.speaker_names = gguf_.get_str_array("sbv2.speaker_names");
    if (c.symbols.empty()) throw std::runtime_error("VITS GGUF has no symbol table");
    for (size_t i = 0; i < c.symbols.size(); ++i) c.symbol_to_id.emplace(c.symbols[i], static_cast<int>(i));
    for (size_t i = 0; i < c.style_names.size(); ++i) c.style_to_id.emplace(c.style_names[i], static_cast<int>(i));
    for (size_t i = 0; i < c.speaker_names.size(); ++i) c.speaker_to_id.emplace(c.speaker_names[i], static_cast<int>(i));
    if (c.resblock_kernel_sizes.empty()) c.resblock_kernel_sizes = {3, 7, 11};
    if (c.upsample_rates.empty()) c.upsample_rates = {8, 8, 2, 2, 2};
    if (c.upsample_kernel_sizes.empty()) c.upsample_kernel_sizes = {16, 16, 8, 2, 2};
    if (c.resblock_dilation_sizes.empty()) {
        for (size_t i = 0; i < c.resblock_kernel_sizes.size(); ++i) {
            c.resblock_dilation_sizes.insert(c.resblock_dilation_sizes.end(), {1, 3, 5});
        }
    }
    style_vectors_ = tensor_to_f32(gguf_.tensor("style_vectors"));
}

std::vector<float> VitsModel::style_vector(int style_id, float weight) const {
    const int C = 256;
    if (style_id < 0 || style_id >= config_.num_styles) {
        throw std::runtime_error("style id out of range");
    }
    if (static_cast<int>(style_vectors_.size()) < C * config_.num_styles) {
        throw std::runtime_error("style vector tensor is too small");
    }
    std::vector<float> out(C);
    for (int c = 0; c < C; ++c) {
        const float mean = style_vectors_[static_cast<size_t>(c)];
        const float v = style_vectors_[static_cast<size_t>(style_id) * C + c];
        out[c] = mean + (v - mean) * weight;
    }
    return out;
}

std::vector<float> VitsModel::vits_attention(const std::vector<float>& q,
                                             const std::vector<float>& k,
                                             const std::vector<float>& v,
                                             const ggml_tensor* rel_k,
                                             const ggml_tensor* rel_v,
                                             int T, int heads, int kdim) const {
    const int C = heads * kdim;
    if (static_cast<int>(q.size()) != T * C) throw std::runtime_error("attention q size mismatch");
    const int rel_positions = static_cast<int>(rel_k->ne[1]);
    const int window = (rel_positions - 1) / 2;
    const auto rk = tensor_to_f32(rel_k);
    const auto rv = tensor_to_f32(rel_v);

    const int ext_len = 2 * T - 1;
    std::vector<float> ext_k(static_cast<size_t>(ext_len) * kdim, 0.0f);
    std::vector<float> ext_v(static_cast<size_t>(ext_len) * kdim, 0.0f);
    if (T > window + 1) {
        const int pad = T - (window + 1);
        for (int m = 0; m < rel_positions; ++m) {
            std::memcpy(&ext_k[static_cast<size_t>(pad + m) * kdim],
                        &rk[static_cast<size_t>(m) * kdim], kdim * sizeof(float));
            std::memcpy(&ext_v[static_cast<size_t>(pad + m) * kdim],
                        &rv[static_cast<size_t>(m) * kdim], kdim * sizeof(float));
        }
    } else {
        const int start = (window + 1) - T;
        for (int m = 0; m < ext_len; ++m) {
            std::memcpy(&ext_k[static_cast<size_t>(m) * kdim],
                        &rk[static_cast<size_t>(start + m) * kdim], kdim * sizeof(float));
            std::memcpy(&ext_v[static_cast<size_t>(m) * kdim],
                        &rv[static_cast<size_t>(start + m) * kdim], kdim * sizeof(float));
        }
    }

    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(kdim));
    std::vector<float> out(static_cast<size_t>(T) * C, 0.0f);
    auto compute_one = [&](int h, int t, std::vector<float>& scores,
                           std::vector<float>& rel_logits) {
        const int off = h * kdim;
        const float* qt = &q[static_cast<size_t>(t) * C + off];
        for (int j = 0; j < T; ++j) {
            const float* kj = &k[static_cast<size_t>(j) * C + off];
            float s = 0.0f;
            for (int c = 0; c < kdim; ++c) s += qt[c] * kj[c];
            scores[j] = s * inv_sqrt;
        }
        for (int m = 0; m < ext_len; ++m) {
            const float* ek = &ext_k[static_cast<size_t>(m) * kdim];
            float s = 0.0f;
            for (int c = 0; c < kdim; ++c) s += qt[c] * ek[c];
            rel_logits[m] = s * inv_sqrt;
        }
        for (int j = 0; j < T; ++j) {
            const int idx = T - 1 + j - t;
            if (idx >= 0 && idx < ext_len) scores[j] += rel_logits[idx];
        }
        softmax_inplace(scores.data(), T);
        float* ot = &out[static_cast<size_t>(t) * C + off];
        for (int c = 0; c < kdim; ++c) ot[c] = 0.0f;
        for (int j = 0; j < T; ++j) {
            const float* vj = &v[static_cast<size_t>(j) * C + off];
            const float p = scores[j];
            for (int c = 0; c < kdim; ++c) ot[c] += p * vj[c];
        }
        // relative value term
        for (int m = 0; m < ext_len; ++m) {
            const int pidx = m - (T - 1) + t;
            if (pidx < 0 || pidx >= T) continue;
            const float p = scores[pidx];
            const float* ev = &ext_v[static_cast<size_t>(m) * kdim];
            for (int c = 0; c < kdim; ++c) ot[c] += p * ev[c];
        }
    };

    const int total_tasks = heads * T;
    const int nthreads = std::min(n_threads_, total_tasks);
    if (nthreads <= 1 || total_tasks < 512) {
        std::vector<float> scores(T);
        std::vector<float> rel_logits(ext_len);
        for (int h = 0; h < heads; ++h) {
            for (int t = 0; t < T; ++t) compute_one(h, t, scores, rel_logits);
        }
    } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nthreads));
        const int chunk = (total_tasks + nthreads - 1) / nthreads;
        for (int tid = 0; tid < nthreads; ++tid) {
            const int begin = tid * chunk;
            const int end = std::min(total_tasks, begin + chunk);
            if (begin >= end) continue;
            workers.emplace_back([&, begin, end]() {
                std::vector<float> scores(T);
                std::vector<float> rel_logits(ext_len);
                for (int idx = begin; idx < end; ++idx) {
                    const int h = idx / T;
                    const int t = idx % T;
                    compute_one(h, t, scores, rel_logits);
                }
            });
        }
        for (auto& w : workers) w.join();
    }
    return out;
}

std::vector<float> VitsModel::encoder(const std::string& prefix, int n_layers, int n_heads,
                                      int kernel_size, int hidden, int filter,
                                      const std::vector<float>& x_in,
                                      const std::vector<float>& g, bool has_g,
                                      int gin_channels) const {
    const int T = static_cast<int>(x_in.size()) / hidden;
    std::vector<float> x = x_in;
    GgmlOps ops(n_threads_);
    for (int i = 0; i < n_layers; ++i) {
        if (i == config_.cond_layer_idx && has_g) {
            auto gw = gguf_.tensor(prefix + ".spk_emb_linear.weight");
            auto gb = gguf_.tensor(prefix + ".spk_emb_linear.bias");
            auto gv = ops.linear(gw, gb, g, 1, gin_channels, hidden);
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < hidden; ++c) {
                    x[static_cast<size_t>(t) * hidden + c] += gv[c];
                }
            }
        }
        const std::string ap = prefix + ".attn_layers." + std::to_string(i);
        std::vector<float> Q, K, V;
        {
            GraphRunner run(ops);
            ggml_context* gctx = run.ctx();
            ggml_tensor* xt = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, T, hidden, 1);
            ggml_tensor* qt = graph_conv1d(gctx, gguf_.tensor(ap + ".conv_q.weight"),
                                           gguf_.tensor(ap + ".conv_q.bias"), xt, 1, 0, 1);
            ggml_tensor* kt = graph_conv1d(gctx, gguf_.tensor(ap + ".conv_k.weight"),
                                           gguf_.tensor(ap + ".conv_k.bias"), xt, 1, 0, 1);
            ggml_tensor* vt = graph_conv1d(gctx, gguf_.tensor(ap + ".conv_v.weight"),
                                           gguf_.tensor(ap + ".conv_v.bias"), xt, 1, 0, 1);
            run.build(qt);
            run.build(kt);
            run.build(vt);
            run.alloc();
            auto xcol = to_conv_input(x, T, hidden);
            ggml_backend_tensor_set(xt, xcol.data(), 0, xcol.size() * sizeof(float));
            run.compute();
            Q = from_conv_output(qt, T, hidden);
            K = from_conv_output(kt, T, hidden);
            V = from_conv_output(vt, T, hidden);
        }
        auto attn = vits_attention(Q, K, V, gguf_.tensor(ap + ".emb_rel_k"),
                                   gguf_.tensor(ap + ".emb_rel_v"), T, n_heads, hidden / n_heads);
        std::vector<float> y;
        {
            GraphRunner run(ops);
            ggml_context* gctx = run.ctx();
            ggml_tensor* attn_t = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, T, hidden, 1);
            ggml_tensor* yt = graph_conv1d(gctx, gguf_.tensor(ap + ".conv_o.weight"),
                                           gguf_.tensor(ap + ".conv_o.bias"), attn_t, 1, 0, 1);
            run.build(yt);
            run.alloc();
            auto attn_col = to_conv_input(attn, T, hidden);
            ggml_backend_tensor_set(attn_t, attn_col.data(), 0, attn_col.size() * sizeof(float));
            run.compute();
            y = from_conv_output(yt, T, hidden);
        }
        for (size_t j = 0; j < x.size(); ++j) x[j] += y[j];
        layernorm_rows(x.data(), T, hidden,
                       gguf_.tensor(prefix + ".norm_layers_1." + std::to_string(i) + ".gamma"),
                       gguf_.tensor(prefix + ".norm_layers_1." + std::to_string(i) + ".beta"),
                       1e-5f);

        const std::string fp = prefix + ".ffn_layers." + std::to_string(i);
        std::vector<float> f2;
        {
            GraphRunner run(ops);
            ggml_context* gctx = run.ctx();
            ggml_tensor* xt = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, T, hidden, 1);
            ggml_tensor* f1 = graph_conv1d(gctx, gguf_.tensor(fp + ".conv_1.weight"),
                                           gguf_.tensor(fp + ".conv_1.bias"), xt, 1,
                                           (kernel_size - 1) / 2, 1);
            f1 = ggml_relu(gctx, f1);
            ggml_tensor* f2t = graph_conv1d(gctx, gguf_.tensor(fp + ".conv_2.weight"),
                                            gguf_.tensor(fp + ".conv_2.bias"), f1, 1,
                                            (kernel_size - 1) / 2, 1);
            run.build(f2t);
            run.alloc();
            auto xcol = to_conv_input(x, T, hidden);
            ggml_backend_tensor_set(xt, xcol.data(), 0, xcol.size() * sizeof(float));
            run.compute();
            f2 = from_conv_output(f2t, T, hidden);
        }
        for (size_t j = 0; j < x.size(); ++j) x[j] += f2[j];
        layernorm_rows(x.data(), T, hidden,
                       gguf_.tensor(prefix + ".norm_layers_2." + std::to_string(i) + ".gamma"),
                       gguf_.tensor(prefix + ".norm_layers_2." + std::to_string(i) + ".beta"),
                       1e-5f);
    }
    return x;
}

std::vector<float> VitsModel::ddconv(const std::string& prefix, int channels, int kernel_size,
                                     int n_layers, const std::vector<float>& x_in,
                                     const std::vector<float>* g, int T) const {
    std::vector<float> x = x_in;
    if (g) {
        for (size_t i = 0; i < x.size(); ++i) x[i] += (*g)[i];
    }
    GgmlOps ops(n_threads_);
    for (int i = 0; i < n_layers; ++i) {
        const int dilation = static_cast<int>(std::pow(kernel_size, i));
        const int pad = (kernel_size * dilation - dilation) / 2;
        const std::string lp = prefix + ".convs_sep." + std::to_string(i);
        auto y = depthwise_conv1d(gguf_.tensor(lp + ".weight"), gguf_.tensor(lp + ".bias"),
                                  x, T, channels, kernel_size, dilation, pad);
        layernorm_rows(y.data(), T, channels,
                       gguf_.tensor(prefix + ".norms_1." + std::to_string(i) + ".gamma"),
                       gguf_.tensor(prefix + ".norms_1." + std::to_string(i) + ".beta"), 1e-5f);
        gelu_inplace(y);
        const std::string cp = prefix + ".convs_1x1." + std::to_string(i);
        y = conv1x1(ops, gguf_.tensor(cp + ".weight"), gguf_.tensor(cp + ".bias"),
                    y, T, channels, channels);
        layernorm_rows(y.data(), T, channels,
                       gguf_.tensor(prefix + ".norms_2." + std::to_string(i) + ".gamma"),
                       gguf_.tensor(prefix + ".norms_2." + std::to_string(i) + ".beta"), 1e-5f);
        gelu_inplace(y);
        for (size_t j = 0; j < x.size(); ++j) x[j] += y[j];
    }
    return x;
}

std::vector<float> VitsModel::sdp_reverse(const std::vector<float>& x,
                                          const std::vector<float>& g, int T,
                                          float noise_scale, unsigned int seed) const {
    GgmlOps ops(n_threads_);
    const int F = config_.sdp_filter_channels;
    auto h = conv1x1(ops, gguf_.tensor("sdp.pre.weight"), gguf_.tensor("sdp.pre.bias"),
                     x, T, config_.hidden_channels, F);
    if (config_.gin_channels > 0) {
        auto cg = conv1x1(ops, gguf_.tensor("sdp.cond.weight"), gguf_.tensor("sdp.cond.bias"),
                          g, 1, config_.gin_channels, F);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < F; ++c) h[static_cast<size_t>(t) * F + c] += cg[c];
        }
    }
    h = ddconv("sdp.convs", F, config_.sdp_kernel_size, 3, h, nullptr, T);
    h = conv1x1(ops, gguf_.tensor("sdp.proj.weight"), gguf_.tensor("sdp.proj.bias"),
                h, T, F, F);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> z0(T), z1(T);
    for (int t = 0; t < T; ++t) {
        z0[t] = dist(rng) * noise_scale;
        z1[t] = dist(rng) * noise_scale;
    }
    auto flip = [&]() { std::swap(z0, z1); };
    auto conv_flow = [&](int flow_idx) {
        const std::string p = "sdp.flows." + std::to_string(flow_idx);
        auto h0 = conv1x1(ops, gguf_.tensor(p + ".pre.weight"), gguf_.tensor(p + ".pre.bias"),
                          z0, T, 1, F);
        h0 = ddconv(p + ".convs", F, 3, 3, h0, &h, T);
        h0 = conv1x1(ops, gguf_.tensor(p + ".proj.weight"), gguf_.tensor(p + ".proj.bias"),
                     h0, T, F, 29);
        const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(F));
        for (int t = 0; t < T; ++t) {
            const float* row = &h0[static_cast<size_t>(t) * 29];
            float w[10], hh[10], d[9];
            for (int i = 0; i < 10; ++i) {
                w[i] = row[i] * inv_sqrt;
                hh[i] = row[10 + i] * inv_sqrt;
            }
            for (int i = 0; i < 9; ++i) d[i] = row[20 + i];
            z1[t] = spline_inverse(z1[t], w, hh, d, 10, 5.0f, 1e-3f, 1e-3f, 1e-3f);
        }
    };
    // Reverse of [E, C0, F, C1, F, C2, F, C3, F] with C0 dropped:
    // F, C3, F, C2, F, C1, F, E.
    flip();
    conv_flow(7);
    flip();
    conv_flow(5);
    flip();
    conv_flow(3);
    flip();
    {
        const auto m = tensor_to_f32(gguf_.tensor("sdp.flows.0.m"));
        const auto logs = tensor_to_f32(gguf_.tensor("sdp.flows.0.logs"));
        for (int t = 0; t < T; ++t) {
            z0[t] = (z0[t] - m[0]) * std::exp(-logs[0]);
            z1[t] = (z1[t] - m[1]) * std::exp(-logs[1]);
        }
    }
    return z0;
}

std::vector<float> VitsModel::dp_forward(const std::vector<float>& x,
                                         const std::vector<float>& g, int T) const {
    GgmlOps ops(n_threads_);
    std::vector<float> h = x;
    if (config_.gin_channels > 0) {
        auto cg = conv1x1(ops, gguf_.tensor("dp.cond.weight"), gguf_.tensor("dp.cond.bias"),
                          g, 1, config_.gin_channels, config_.hidden_channels);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < config_.hidden_channels; ++c) {
                h[static_cast<size_t>(t) * config_.hidden_channels + c] += cg[c];
            }
        }
    }
    h = ops.conv1d(gguf_.tensor("dp.conv_1.weight"), gguf_.tensor("dp.conv_1.bias"),
                   h, T, config_.hidden_channels, config_.dp_filter_channels,
                   config_.dp_kernel_size, 1, config_.dp_kernel_size / 2, 1);
    relu_inplace(h);
    layernorm_rows(h.data(), T, config_.dp_filter_channels,
                   gguf_.tensor("dp.norm_1.gamma"), gguf_.tensor("dp.norm_1.beta"), 1e-5f);
    h = ops.conv1d(gguf_.tensor("dp.conv_2.weight"), gguf_.tensor("dp.conv_2.bias"),
                   h, T, config_.dp_filter_channels, config_.dp_filter_channels,
                   config_.dp_kernel_size, 1, config_.dp_kernel_size / 2, 1);
    relu_inplace(h);
    layernorm_rows(h.data(), T, config_.dp_filter_channels,
                   gguf_.tensor("dp.norm_2.gamma"), gguf_.tensor("dp.norm_2.beta"), 1e-5f);
    auto logw = conv1x1(ops, gguf_.tensor("dp.proj.weight"), gguf_.tensor("dp.proj.bias"),
                        h, T, config_.dp_filter_channels, 1);
    return logw;
}

std::vector<float> VitsModel::flow_reverse(const std::vector<float>& x_in,
                                           const std::vector<float>& g, int T) const {
    const int C = config_.inter_channels;
    const int half = C / 2;
    const int hidden = config_.hidden_channels;
    std::vector<float> x = x_in;
    GgmlOps ops(n_threads_);
    for (int i = 2 * config_.n_flow_layer - 1; i >= 0; --i) {
        if (i % 2 == 1) {
            for (int t = 0; t < T; ++t) {
                std::reverse(x.begin() + static_cast<size_t>(t) * C,
                             x.begin() + static_cast<size_t>(t + 1) * C);
            }
            continue;
        }
        const std::string p = "flow.flows." + std::to_string(i);
        std::vector<float> x0(static_cast<size_t>(T) * half);
        std::vector<float> x1(static_cast<size_t>(T) * half);
        for (int t = 0; t < T; ++t) {
            std::memcpy(&x0[static_cast<size_t>(t) * half], &x[static_cast<size_t>(t) * C],
                        half * sizeof(float));
            std::memcpy(&x1[static_cast<size_t>(t) * half],
                        &x[static_cast<size_t>(t) * C + half], half * sizeof(float));
        }
        auto h = conv1x1(ops, gguf_.tensor(p + ".pre.weight"), gguf_.tensor(p + ".pre.bias"),
                         x0, T, half, hidden);
        h = encoder(p + ".enc", config_.n_layers_trans_flow, config_.n_heads,
                    config_.flow_kernel_size, hidden, config_.filter_channels, h, g,
                    config_.use_spk_conditioned_encoder && config_.gin_channels > 0,
                    config_.gin_channels);
        auto m = conv1x1(ops, gguf_.tensor(p + ".post.weight"), gguf_.tensor(p + ".post.bias"),
                         h, T, hidden, half);
        for (size_t j = 0; j < x1.size(); ++j) x1[j] -= m[j];
        for (int t = 0; t < T; ++t) {
            std::memcpy(&x[static_cast<size_t>(t) * C], &x0[static_cast<size_t>(t) * half],
                        half * sizeof(float));
            std::memcpy(&x[static_cast<size_t>(t) * C + half],
                        &x1[static_cast<size_t>(t) * half], half * sizeof(float));
        }
    }
    return x;
}

std::vector<float> VitsModel::decoder(const std::vector<float>& x_in,
                                      const std::vector<float>& g, int T) const {
    GgmlOps ops(n_threads_);
    const int init_ch = config_.upsample_initial_channel;
    const int num_ups = static_cast<int>(config_.upsample_rates.size());
    const int num_kernels = static_cast<int>(config_.resblock_kernel_sizes.size());

    ggml_init_params params{};
    params.mem_size = 32 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    ggml_context* ctx = ggml_init(params);
    if (!ctx) throw std::runtime_error("ggml_init failed (decoder)");
    ggml_cgraph* graph = ggml_new_graph_custom(ctx, 4096, false);

    // z is stored on the host as [T, C]; ggml's [T, C, 1] tensor has T as the
    // fastest axis, so transpose before copying.
    ggml_tensor* x_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, config_.inter_channels, 1);
    ggml_tensor* g_t = nullptr;
    if (config_.gin_channels > 0) {
        g_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, config_.gin_channels, 1);
    }

    ggml_tensor* x = graph_conv1d(ctx, gguf_.tensor("dec.conv_pre.weight"),
                                  gguf_.tensor("dec.conv_pre.bias"), x_t, 1, 3, 1, GGML_TYPE_F16);
    if (g_t) {
        ggml_tensor* cg = graph_conv1d(ctx, gguf_.tensor("dec.cond.weight"),
                                       gguf_.tensor("dec.cond.bias"), g_t, 1, 0, 1, GGML_TYPE_F16);
        x = ggml_add(ctx, x, cg);
    }

    auto build_resblock = [&](const std::string& prefix, int channels, int kernel,
                              const int* dilations, ggml_tensor* in) -> ggml_tensor* {
        ggml_tensor* y = in;
        for (int j = 0; j < 3; ++j) {
            ggml_tensor* xt = ggml_leaky_relu(ctx, y, 0.1f, false);
            const int d = dilations[j];
            xt = graph_conv1d(ctx, gguf_.tensor(prefix + ".convs1." + std::to_string(j) + ".weight"),
                              gguf_.tensor(prefix + ".convs1." + std::to_string(j) + ".bias"),
                              xt, 1, d * (kernel - 1) / 2, d, GGML_TYPE_F16);
            xt = ggml_leaky_relu(ctx, xt, 0.1f, false);
            xt = graph_conv1d(ctx, gguf_.tensor(prefix + ".convs2." + std::to_string(j) + ".weight"),
                              gguf_.tensor(prefix + ".convs2." + std::to_string(j) + ".bias"),
                              xt, 1, (kernel - 1) / 2, 1, GGML_TYPE_F16);
            y = ggml_add(ctx, y, xt);
        }
        return y;
    };

    int t_cur = T;
    for (int i = 0; i < num_ups; ++i) {
        x = ggml_leaky_relu(ctx, x, 0.1f, false);
        const int in_ch = init_ch / (1 << i);
        const int out_ch = init_ch / (1 << (i + 1));
        const int stride = config_.upsample_rates[i];
        const int k = config_.upsample_kernel_sizes[i];
        const int pad = (k - stride) / 2;
        const std::string up = "dec.ups." + std::to_string(i);
        x = graph_conv_transpose1d(ctx, gguf_.tensor(up + ".weight"),
                                   gguf_.tensor(up + ".bias"), x, stride, pad);
        t_cur *= stride;
        ggml_tensor* sum = nullptr;
        for (int j = 0; j < num_kernels; ++j) {
            const int idx = i * num_kernels + j;
            const int dilations[3] = {
                config_.resblock_dilation_sizes[static_cast<size_t>(j) * 3 + 0],
                config_.resblock_dilation_sizes[static_cast<size_t>(j) * 3 + 1],
                config_.resblock_dilation_sizes[static_cast<size_t>(j) * 3 + 2],
            };
            ggml_tensor* rb = build_resblock("dec.resblocks." + std::to_string(idx), out_ch,
                                             config_.resblock_kernel_sizes[j], dilations, x);
            sum = sum ? ggml_add(ctx, sum, rb) : rb;
        }
        x = ggml_scale(ctx, sum, 1.0f / static_cast<float>(num_kernels));
    }
    x = ggml_leaky_relu(ctx, x, 0.1f, false);
    x = graph_conv1d(ctx, gguf_.tensor("dec.conv_post.weight"), nullptr, x, 1, 3, 1, GGML_TYPE_F16);
    x = ggml_tanh(ctx, x);
    ggml_build_forward_expand(graph, x);

    std::vector<float> x_col(static_cast<size_t>(T) * config_.inter_channels);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < config_.inter_channels; ++c) {
            x_col[static_cast<size_t>(c) * T + t] =
                x_in[static_cast<size_t>(t) * config_.inter_channels + c];
        }
    }
    ggml_backend_sched_reset(ops.scheduler());
    if (!ggml_backend_sched_alloc_graph(ops.scheduler(), graph)) {
        ggml_free(ctx);
        throw std::runtime_error("ggml_backend_sched_alloc_graph failed (decoder)");
    }
    ggml_backend_tensor_set(x_t, x_col.data(), 0, x_col.size() * sizeof(float));
    if (g_t) ggml_backend_tensor_set(g_t, g.data(), 0, g.size() * sizeof(float));
    if (ggml_backend_sched_graph_compute(ops.scheduler(), graph) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error("ggml scheduler decoder compute failed");
    }
    std::vector<float> audio(static_cast<size_t>(t_cur));
    ggml_backend_tensor_get(x, audio.data(), 0, audio.size() * sizeof(float));
    ggml_free(ctx);
    return audio;
}

std::vector<float> VitsModel::synthesize(const std::vector<int>& phone_ids,
                                         const std::vector<int>& tone_ids,
                                         const std::vector<int>& lang_ids,
                                         const std::vector<float>& bert_features,
                                         const std::vector<float>& style_vec,
                                         const SynthesisParams& params) const {
    const int T = static_cast<int>(phone_ids.size());
    if (T <= 0) throw std::runtime_error("empty phone sequence");
    if (tone_ids.size() != static_cast<size_t>(T) || lang_ids.size() != static_cast<size_t>(T)) {
        throw std::runtime_error("phone/tone/language length mismatch");
    }
    if (bert_features.size() != static_cast<size_t>(T) * config_.bert_dim) {
        throw std::runtime_error("BERT feature shape mismatch");
    }
    if (style_vec.size() != 256) throw std::runtime_error("style vector must have 256 elements");

    GgmlOps ops(n_threads_);
    const bool profile = std::getenv("SBV2_PROFILE") != nullptr;
    auto now = []() { return std::chrono::steady_clock::now(); };
    const auto t_start = now();
    const int H = config_.hidden_channels;
    const int C = config_.inter_channels;

    std::vector<float> g;
    if (config_.gin_channels > 0) {
        g = embedding_column(gguf_.tensor("emb_g.weight"), params.speaker_id, config_.gin_channels);
    }

    // --- text encoder input ------------------------------------------------
    auto x = embedding_rows(gguf_.tensor("enc_p.emb.weight"), phone_ids, H);
    auto tone = embedding_rows(gguf_.tensor("enc_p.tone_emb.weight"), tone_ids, H);
    auto lang = embedding_rows(gguf_.tensor("enc_p.language_emb.weight"), lang_ids, H);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] += tone[i] + lang[i];
    }
    const std::string bert_prefix = config_.is_jp_extra ? "enc_p.bert_proj" : "enc_p.ja_bert_proj";
    auto bert = ops.conv1d(gguf_.tensor(bert_prefix + ".weight"), gguf_.tensor(bert_prefix + ".bias"),
                           bert_features, T, config_.bert_dim, H, 1, 1, 0, 1);
    for (size_t i = 0; i < x.size(); ++i) x[i] += bert[i];
    auto style = ops.linear(gguf_.tensor("enc_p.style_proj.weight"),
                            gguf_.tensor("enc_p.style_proj.bias"), style_vec, 1, 256, H);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < H; ++c) {
            x[static_cast<size_t>(t) * H + c] += style[c];
        }
    }
    const float scale = std::sqrt(static_cast<float>(H));
    for (float& v : x) v *= scale;

    x = encoder("enc_p.encoder", config_.n_layers, config_.n_heads, config_.kernel_size,
                H, config_.filter_channels, x, g,
                config_.use_spk_conditioned_encoder && config_.gin_channels > 0,
                config_.gin_channels);
    const auto t_enc = now();
    auto stats = conv1x1(ops, gguf_.tensor("enc_p.proj.weight"), gguf_.tensor("enc_p.proj.bias"),
                         x, T, H, C * 2);
    std::vector<float> m_p(static_cast<size_t>(T) * C), logs_p(static_cast<size_t>(T) * C);
    for (int t = 0; t < T; ++t) {
        std::memcpy(&m_p[static_cast<size_t>(t) * C],
                    &stats[static_cast<size_t>(t) * C * 2], C * sizeof(float));
        std::memcpy(&logs_p[static_cast<size_t>(t) * C],
                    &stats[static_cast<size_t>(t) * C * 2 + C], C * sizeof(float));
    }

    unsigned int base_seed = params.seed;
    if (base_seed == 0) base_seed = std::random_device{}();
    auto sdp = sdp_reverse(x, g, T, params.noise_scale_w, base_seed);
    auto dp = dp_forward(x, g, T);
    const auto t_dp = now();
    std::vector<int> durations(T);
    int total_frames = 0;
    for (int t = 0; t < T; ++t) {
        const float logw = sdp[t] * params.sdp_ratio + dp[t] * (1.0f - params.sdp_ratio);
        const float w = std::exp(logw) * params.length;
        int d = static_cast<int>(std::ceil(w));
        if (d < 0) d = 0;
        durations[t] = d;
        total_frames += d;
    }
    if (total_frames <= 0) {
        durations[0] = 1;
        total_frames = 1;
    }
    std::vector<float> m_exp(static_cast<size_t>(total_frames) * C);
    std::vector<float> logs_exp(static_cast<size_t>(total_frames) * C);
    int frame = 0;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < durations[t]; ++r) {
            std::memcpy(&m_exp[static_cast<size_t>(frame) * C],
                        &m_p[static_cast<size_t>(t) * C], C * sizeof(float));
            std::memcpy(&logs_exp[static_cast<size_t>(frame) * C],
                        &logs_p[static_cast<size_t>(t) * C], C * sizeof(float));
            ++frame;
        }
    }
    std::mt19937 rng(base_seed + 1);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> z_p(static_cast<size_t>(total_frames) * C);
    for (size_t i = 0; i < z_p.size(); ++i) {
        z_p[i] = m_exp[i] + dist(rng) * std::exp(logs_exp[i]) * params.noise;
    }
    auto z = flow_reverse(z_p, g, total_frames);
    const auto t_flow = now();
    auto audio = decoder(z, g, total_frames);
    const auto t_dec = now();
    if (profile) {
        std::fprintf(stderr,
                     "[profile:vits] enc_p=%.3f s  sdp+dp=%.3f s  flow=%.3f s  decoder=%.3f s\n",
                     std::chrono::duration<double>(t_enc - t_start).count(),
                     std::chrono::duration<double>(t_dp - t_enc).count(),
                     std::chrono::duration<double>(t_flow - t_dp).count(),
                     std::chrono::duration<double>(t_dec - t_flow).count());
    }
    return audio;
}

}  // namespace sbv2
