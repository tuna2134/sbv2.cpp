#pragma once

#include <cstddef>
#include <stdexcept>

#include "ggml.h"
#include "ggml_ops.h"

namespace sbv2 {

// Helpers for building larger ggml graphs (convolution blocks, decoder, ...).
// They only add nodes to a graph context; allocation and execution are done
// once by the caller through ggml_backend_sched, following llama.cpp's graph
// construction style.

inline ggml_tensor* graph_as_f32(ggml_context* ctx, ggml_tensor* t) {
    if (t->type == GGML_TYPE_F32) return t;
    return ggml_cast(ctx, t, GGML_TYPE_F32);
}

inline ggml_tensor* graph_add_bias(ggml_context* ctx, ggml_tensor* y, ggml_tensor* bias) {
    if (!bias) return y;
    if (y->ne[1] != bias->ne[0]) {
        throw std::runtime_error("graph_add_bias: channel mismatch");
    }
    // Conv output is [T, C, N]; ggml_add needs the bias as [1, C] to repeat
    // along the time axis.
    ggml_tensor* b = ggml_reshape_2d(ctx, graph_as_f32(ctx, bias), 1, bias->ne[0]);
    return ggml_add(ctx, y, b);
}

inline ggml_tensor* graph_conv1d(ggml_context* ctx, ggml_tensor* w, ggml_tensor* bias,
                                 ggml_tensor* x, int stride, int pad, int dilation,
                                 ggml_type im2col_type = GGML_TYPE_F32) {
    if (x->ne[1] != w->ne[1]) {
        throw std::runtime_error("graph_conv1d: input channel mismatch");
    }
    // Same arithmetic as ggml_conv_1d but with an F32 im2col buffer. F16
    // im2col is noticeably less accurate for the VITS/DeBERTa workloads.
    ggml_tensor* im2col = ggml_im2col(ctx, w, x, stride, 0, pad, 0, dilation, 0, false, im2col_type);
    ggml_tensor* y = ggml_mul_mat(
        ctx,
        ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]),
        ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1], w->ne[2]));
    y = ggml_reshape_3d(ctx, y, im2col->ne[1], im2col->ne[2], w->ne[2]);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
    return graph_add_bias(ctx, y, bias);
}

inline ggml_tensor* graph_conv_transpose1d(ggml_context* ctx, ggml_tensor* w, ggml_tensor* bias,
                                           ggml_tensor* x, int stride, int pad) {
    if (x->ne[1] != w->ne[2]) {
        throw std::runtime_error("graph_conv_transpose1d: input channel mismatch");
    }
    const int k = static_cast<int>(w->ne[0]);
    const int t_in = static_cast<int>(x->ne[0]);
    const int full_len = (t_in - 1) * stride + k;
    const int out_len = full_len - 2 * pad;
    ggml_tensor* full = ggml_conv_transpose_1d(ctx, w, x, stride, 0, 1);
    ggml_tensor* cropped = ggml_view_3d(ctx, full, out_len, full->ne[1], full->ne[2],
                                        full->nb[1], full->nb[2],
                                        static_cast<size_t>(pad) * full->nb[0]);
    cropped = ggml_cont(ctx, cropped);
    return graph_add_bias(ctx, cropped, bias);
}

inline ggml_tensor* graph_linear(ggml_context* ctx, ggml_tensor* w, ggml_tensor* bias,
                                 ggml_tensor* x) {
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    if (bias) y = ggml_add(ctx, y, graph_as_f32(ctx, bias));
    return y;
}

inline ggml_tensor* graph_layernorm(ggml_context* ctx, ggml_tensor* x,
                                    ggml_tensor* gamma, ggml_tensor* beta, float eps) {
    // x is [channels, tokens] so ggml_norm normalizes over the channel axis.
    ggml_tensor* y = ggml_norm(ctx, x, eps);
    if (gamma) {
        ggml_tensor* g = ggml_reshape_2d(ctx, graph_as_f32(ctx, gamma), x->ne[0], 1);
        y = ggml_mul(ctx, y, g);
    }
    if (beta) {
        ggml_tensor* b = ggml_reshape_2d(ctx, graph_as_f32(ctx, beta), x->ne[0], 1);
        y = ggml_add(ctx, y, b);
    }
    return y;
}

// RAII helper for building one multi-op graph and running it through a
// persistent ggml_backend_sched, similar to llama.cpp's graph execution.
class GraphRunner {
public:
    GraphRunner(GgmlOps& ops, size_t mem_size = 16 * 1024 * 1024, int max_nodes = 4096)
        : ops_(ops) {
        ggml_init_params params{};
        params.mem_size = mem_size;
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        ctx_ = ggml_init(params);
        if (!ctx_) throw std::runtime_error("GraphRunner: ggml_init failed");
        graph_ = ggml_new_graph_custom(ctx_, max_nodes, false);
    }

    ~GraphRunner() {
        if (ctx_) ggml_free(ctx_);
    }

    GraphRunner(const GraphRunner&) = delete;
    GraphRunner& operator=(const GraphRunner&) = delete;

    ggml_context* ctx() const { return ctx_; }
    ggml_cgraph* graph() const { return graph_; }

    void build(ggml_tensor* out) { ggml_build_forward_expand(graph_, out); }

    void alloc() {
        ggml_backend_sched_reset(ops_.scheduler());
        if (!ggml_backend_sched_alloc_graph(ops_.scheduler(), graph_)) {
            throw std::runtime_error("GraphRunner: ggml_backend_sched_alloc_graph failed");
        }
    }

    void compute() {
        if (ggml_backend_sched_graph_compute(ops_.scheduler(), graph_) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("GraphRunner: ggml_backend_sched_graph_compute failed");
        }
    }

private:
    GgmlOps& ops_;
    ggml_context* ctx_ = nullptr;
    ggml_cgraph* graph_ = nullptr;
};

}  // namespace sbv2
