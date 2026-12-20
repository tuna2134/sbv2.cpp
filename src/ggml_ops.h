#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

namespace sbv2 {

inline float tensor_get_f32(const ggml_tensor* t, size_t i) {
    if (t->type == GGML_TYPE_F32) {
        return static_cast<const float*>(t->data)[i];
    }
    if (t->type == GGML_TYPE_F16) {
        return ggml_fp16_to_fp32(static_cast<const ggml_fp16_t*>(t->data)[i]);
    }
    throw std::runtime_error("unsupported tensor type for scalar read");
}

inline std::vector<float> tensor_to_f32(const ggml_tensor* t) {
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        const auto* p = static_cast<const float*>(t->data);
        out.assign(p, p + n);
    } else if (t->type == GGML_TYPE_F16) {
        const auto* p = static_cast<const ggml_fp16_t*>(t->data);
        for (size_t i = 0; i < n; ++i) out[i] = ggml_fp16_to_fp32(p[i]);
    } else {
        throw std::runtime_error("unsupported tensor type for conversion");
    }
    return out;
}

// Thin CPU-only wrapper around the ggml compute graph API.  One graph is
// built per call; this keeps the code simple while all heavy arithmetic
// (matmul and convolution) is still performed by ggml.
class GgmlOps {
public:
    explicit GgmlOps(int n_threads = 0);
    ~GgmlOps();
    GgmlOps(const GgmlOps&) = delete;
    GgmlOps& operator=(const GgmlOps&) = delete;

    // x is [T, in] row-major.  w is ggml [in, out].  Result is [T, out].
    std::vector<float> linear(const ggml_tensor* w, const ggml_tensor* bias,
                              const std::vector<float>& x, int T, int in, int out) const;

    // x is [T, cin] row-major.  w is ggml [k, cin, cout].
    // Result is [Tout, cout].
    std::vector<float> conv1d(const ggml_tensor* w, const ggml_tensor* bias,
                              const std::vector<float>& x, int T, int cin, int cout,
                              int k, int stride, int pad, int dilation) const;

    // x is [T, cin].  w is ggml [k, cout, cin].  Result is [T*stride, cout].
    std::vector<float> conv_transpose1d(const ggml_tensor* w, const ggml_tensor* bias,
                                        const std::vector<float>& x, int T, int cin, int cout,
                                        int k, int stride, int pad) const;

    int n_threads() const { return n_threads_; }
    ggml_backend_sched_t scheduler() const { return sched_; }

private:
    int n_threads_ = 0;
    ggml_backend_t backend_ = nullptr;
    ggml_backend_sched_t sched_ = nullptr;
};

}  // namespace sbv2
