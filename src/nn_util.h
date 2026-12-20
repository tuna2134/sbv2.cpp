#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "ggml.h"
#include "ggml_ops.h"

namespace sbv2 {

inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f));
}

inline float leaky_relu(float x, float slope = 0.1f) {
    return x >= 0.0f ? x : x * slope;
}

inline void layernorm_rows(float* x, int rows, int cols, const ggml_tensor* gamma,
                           const ggml_tensor* beta, float eps) {
    for (int r = 0; r < rows; ++r) {
        float* row = x + static_cast<size_t>(r) * cols;
        double mean = 0.0;
        for (int c = 0; c < cols; ++c) mean += row[c];
        mean /= cols;
        double var = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double d = row[c] - mean;
            var += d * d;
        }
        var /= cols;
        const float inv = static_cast<float>(1.0 / std::sqrt(var + eps));
        for (int c = 0; c < cols; ++c) {
            float y = (row[c] - static_cast<float>(mean)) * inv;
            if (gamma) y *= tensor_get_f32(gamma, static_cast<size_t>(c));
            if (beta) y += tensor_get_f32(beta, static_cast<size_t>(c));
            row[c] = y;
        }
    }
}

inline void softmax_inplace(float* x, int n) {
    float m = x[0];
    for (int i = 1; i < n; ++i) m = std::max(m, x[i]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - m);
        sum += x[i];
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

}  // namespace sbv2
