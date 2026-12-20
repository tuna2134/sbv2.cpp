#include "ggml_ops.h"

#include <cstring>
#include <stdexcept>

#include "ggml-cpu.h"

namespace sbv2 {

namespace {

constexpr size_t kGraphContextBytes = 8 * 1024 * 1024;
constexpr int kGraphMaxNodes = 256;

struct GraphScope {
    ggml_context* ctx = nullptr;
    ggml_cgraph* graph = nullptr;

    GraphScope() {
        ggml_init_params params{};
        params.mem_size = kGraphContextBytes;
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        ctx = ggml_init(params);
        if (!ctx) throw std::runtime_error("ggml_init failed");
        graph = ggml_new_graph_custom(ctx, kGraphMaxNodes, false);
    }

    ~GraphScope() {
        if (ctx) ggml_free(ctx);
    }
};

void add_bias(std::vector<float>& y, const ggml_tensor* bias, int rows, int cols) {
    if (!bias) return;
    if (bias->ne[0] != cols) {
        throw std::runtime_error("bias/output size mismatch");
    }
    for (int r = 0; r < rows; ++r) {
        float* row = y.data() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            row[c] += tensor_get_f32(bias, static_cast<size_t>(c));
        }
    }
}

}  // namespace

GgmlOps::GgmlOps(int n_threads) : n_threads_(n_threads) {
    backend_ = ggml_backend_cpu_init();
    if (!backend_) throw std::runtime_error("ggml_backend_cpu_init failed");
    if (n_threads_ <= 0) {
        n_threads_ = 4;
    }
    ggml_backend_cpu_set_n_threads(backend_, n_threads_);
    ggml_backend_t backends[1] = {backend_};
    ggml_backend_buffer_type_t bufts[1] = {ggml_backend_cpu_buffer_type()};
    // A persistent scheduler (as in llama.cpp's llama_context) reuses the
    // compute buffers across graphs instead of allocating a fresh allocator
    // for every single operation.
    sched_ = ggml_backend_sched_new(backends, bufts, 1, 4096, false, false);
    if (!sched_) throw std::runtime_error("ggml_backend_sched_new failed");
}

GgmlOps::~GgmlOps() {
    if (sched_) ggml_backend_sched_free(sched_);
    if (backend_) ggml_backend_free(backend_);
}

std::vector<float> GgmlOps::linear(const ggml_tensor* w, const ggml_tensor* bias,
                                   const std::vector<float>& x, int T, int in, int out) const {
    if (w->ne[0] != in || w->ne[1] != out) {
        throw std::runtime_error("linear weight shape mismatch");
    }
    if (static_cast<int64_t>(x.size()) != static_cast<int64_t>(T) * in) {
        throw std::runtime_error("linear input size mismatch");
    }
    GraphScope scope;
    ggml_tensor* x_t = ggml_new_tensor_2d(scope.ctx, GGML_TYPE_F32, in, T);
    ggml_tensor* y_t = ggml_mul_mat(scope.ctx, const_cast<ggml_tensor*>(w), x_t);
    ggml_build_forward_expand(scope.graph, y_t);
    ggml_backend_sched_reset(sched_);
    if (!ggml_backend_sched_alloc_graph(sched_, scope.graph)) {
        throw std::runtime_error("ggml_backend_sched_alloc_graph failed (linear)");
    }
    ggml_backend_tensor_set(x_t, x.data(), 0, x.size() * sizeof(float));
    if (ggml_backend_sched_graph_compute(sched_, scope.graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("ggml scheduler linear compute failed");
    }
    std::vector<float> y(static_cast<size_t>(T) * out);
    ggml_backend_tensor_get(y_t, y.data(), 0, y.size() * sizeof(float));
    add_bias(y, bias, T, out);
    return y;
}

std::vector<float> GgmlOps::conv1d(const ggml_tensor* w, const ggml_tensor* bias,
                                   const std::vector<float>& x, int T, int cin, int cout,
                                   int k, int stride, int pad, int dilation) const {
    if (w->ne[0] != k || w->ne[1] != cin || w->ne[2] != cout) {
        throw std::runtime_error("conv1d weight shape mismatch");
    }
    if (static_cast<int64_t>(x.size()) != static_cast<int64_t>(T) * cin) {
        throw std::runtime_error("conv1d input size mismatch");
    }
    const int tout = (T + 2 * pad - dilation * (k - 1) - 1) / stride + 1;
    GraphScope scope;
    ggml_tensor* x_t = ggml_new_tensor_3d(scope.ctx, GGML_TYPE_F32, T, cin, 1);
    // Same math as ggml_conv_1d, but keep the im2col buffer in F32 instead of
    // F16.  The acoustic model is sensitive to the reduced precision of the
    // F16 im2col path (especially around softmax in attention).
    ggml_tensor* im2col = ggml_im2col(scope.ctx, const_cast<ggml_tensor*>(w), x_t,
                                      stride, 0, pad, 0, dilation, 0, false, GGML_TYPE_F32);
    ggml_tensor* y_t = ggml_mul_mat(
        scope.ctx,
        ggml_reshape_2d(scope.ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]),
        ggml_reshape_2d(scope.ctx, const_cast<ggml_tensor*>(w), w->ne[0] * w->ne[1], w->ne[2]));
    y_t = ggml_reshape_3d(scope.ctx, y_t, im2col->ne[1], im2col->ne[2], w->ne[2]);
    y_t = ggml_cont(scope.ctx, ggml_permute(scope.ctx, y_t, 0, 2, 1, 3));
    ggml_build_forward_expand(scope.graph, y_t);
    ggml_backend_sched_reset(sched_);
    if (!ggml_backend_sched_alloc_graph(sched_, scope.graph)) {
        throw std::runtime_error("ggml_backend_sched_alloc_graph failed (conv1d)");
    }
    // Host layout is [T, C] (row-major).  ggml's [T, C] tensor has T as the
    // fastest axis, so transpose the input before copying it.
    std::vector<float> x_col(x.size());
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < cin; ++c) {
            x_col[static_cast<size_t>(c) * T + t] = x[static_cast<size_t>(t) * cin + c];
        }
    }
    ggml_backend_tensor_set(x_t, x_col.data(), 0, x_col.size() * sizeof(float));
    if (ggml_backend_sched_graph_compute(sched_, scope.graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("ggml scheduler conv1d compute failed");
    }
    // ggml_conv_1d returns [Tout, Cout, 1] for a single batch item, with
    // Tout as the fastest axis.  Convert back to the host [Tout, Cout] layout.
    std::vector<float> y(static_cast<size_t>(tout) * cout);
    std::vector<float> y_col(y.size());
    ggml_backend_tensor_get(y_t, y_col.data(), 0, y_col.size() * sizeof(float));
    for (int t = 0; t < tout; ++t) {
        for (int c = 0; c < cout; ++c) {
            y[static_cast<size_t>(t) * cout + c] = y_col[static_cast<size_t>(c) * tout + t];
        }
    }
    add_bias(y, bias, tout, cout);
    return y;
}

std::vector<float> GgmlOps::conv_transpose1d(const ggml_tensor* w, const ggml_tensor* bias,
                                             const std::vector<float>& x, int T, int cin, int cout,
                                             int k, int stride, int pad) const {
    if (w->ne[0] != k || w->ne[1] != cout || w->ne[2] != cin) {
        throw std::runtime_error("conv_transpose1d weight shape mismatch");
    }
    if (static_cast<int64_t>(x.size()) != static_cast<int64_t>(T) * cin) {
        throw std::runtime_error("conv_transpose1d input size mismatch");
    }
    const int full_len = (T - 1) * stride + k;
    const int out_len = full_len - 2 * pad;
    GraphScope scope;
    ggml_tensor* x_t = ggml_new_tensor_2d(scope.ctx, GGML_TYPE_F32, T, cin);
    ggml_tensor* y_t = ggml_conv_transpose_1d(scope.ctx, const_cast<ggml_tensor*>(w), x_t, stride, 0, 1);
    ggml_build_forward_expand(scope.graph, y_t);
    ggml_backend_sched_reset(sched_);
    if (!ggml_backend_sched_alloc_graph(sched_, scope.graph)) {
        throw std::runtime_error("ggml_backend_sched_alloc_graph failed (conv_transpose1d)");
    }
    std::vector<float> x_col(x.size());
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < cin; ++c) {
            x_col[static_cast<size_t>(c) * T + t] = x[static_cast<size_t>(t) * cin + c];
        }
    }
    ggml_backend_tensor_set(x_t, x_col.data(), 0, x_col.size() * sizeof(float));
    if (ggml_backend_sched_graph_compute(sched_, scope.graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("ggml scheduler conv_transpose1d compute failed");
    }
    std::vector<float> full_col(static_cast<size_t>(full_len) * cout);
    ggml_backend_tensor_get(y_t, full_col.data(), 0, full_col.size() * sizeof(float));
    std::vector<float> y(static_cast<size_t>(out_len) * cout);
    for (int t = 0; t < out_len; ++t) {
        for (int c = 0; c < cout; ++c) {
            y[static_cast<size_t>(t) * cout + c] =
                full_col[static_cast<size_t>(c) * full_len + t + pad];
        }
    }
    add_bias(y, bias, out_len, cout);
    return y;
}

}  // namespace sbv2
