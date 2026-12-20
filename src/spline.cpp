#include "spline.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sbv2 {

namespace {

float softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

}  // namespace

float spline_inverse(float input, const float* unnorm_w, const float* unnorm_h,
                     const float* unnorm_d, int num_bins, float tail_bound,
                     float min_bin_width, float min_bin_height, float min_derivative) {
    if (input < -tail_bound || input > tail_bound) return input;

    std::vector<float> widths(num_bins), heights(num_bins);
    float max_w = unnorm_w[0];
    float max_h = unnorm_h[0];
    for (int i = 1; i < num_bins; ++i) {
        max_w = std::max(max_w, unnorm_w[i]);
        max_h = std::max(max_h, unnorm_h[i]);
    }
    double sum_w = 0.0, sum_h = 0.0;
    for (int i = 0; i < num_bins; ++i) {
        widths[i] = std::exp(unnorm_w[i] - max_w);
        heights[i] = std::exp(unnorm_h[i] - max_h);
        sum_w += widths[i];
        sum_h += heights[i];
    }
    for (int i = 0; i < num_bins; ++i) {
        widths[i] = min_bin_width + (1.0f - min_bin_width * num_bins) *
                                        static_cast<float>(widths[i] / sum_w);
        heights[i] = min_bin_height + (1.0f - min_bin_height * num_bins) *
                                          static_cast<float>(heights[i] / sum_h);
    }
    std::vector<float> cumw(num_bins + 1), cumh(num_bins + 1);
    cumw[0] = -tail_bound;
    cumh[0] = -tail_bound;
    for (int i = 0; i < num_bins; ++i) {
        cumw[i + 1] = cumw[i] + widths[i] * (2.0f * tail_bound);
        cumh[i + 1] = cumh[i] + heights[i] * (2.0f * tail_bound);
    }
    cumw[num_bins] = tail_bound;
    cumh[num_bins] = tail_bound;
    // PyTorch recomputes the bin widths after scaling the cumulative
    // boundaries to [left, right] and [bottom, top].
    for (int i = 0; i < num_bins; ++i) {
        widths[i] = cumw[i + 1] - cumw[i];
        heights[i] = cumh[i + 1] - cumh[i];
    }

    std::vector<float> derivs(num_bins + 1);
    derivs[0] = 1.0f;
    derivs[num_bins] = 1.0f;
    for (int i = 1; i < num_bins; ++i) {
        derivs[i] = min_derivative + softplus(unnorm_d[i - 1]);
    }

    int count = 0;
    for (int i = 0; i <= num_bins; ++i) {
        float loc = cumh[i];
        if (i == num_bins) loc += 1e-6f;
        if (input >= loc) ++count;
    }
    int bin = count - 1;
    bin = std::clamp(bin, 0, num_bins - 1);

    const float cumw_bin = cumw[bin];
    const float w_bin = widths[bin];
    const float cumh_bin = cumh[bin];
    const float h_bin = heights[bin];
    const float delta = h_bin / w_bin;
    const float d0 = derivs[bin];
    const float d1 = derivs[bin + 1];
    const float t = input - cumh_bin;

    const float a = t * (d0 + d1 - 2.0f * delta) + h_bin * (delta - d0);
    const float b = h_bin * d0 - t * (d0 + d1 - 2.0f * delta);
    const float c = -delta * t;
    float disc = b * b - 4.0f * a * c;
    if (disc < 0.0f) disc = 0.0f;
    const float root = (2.0f * c) / (-b - std::sqrt(disc));
    return root * w_bin + cumw_bin;
}

}  // namespace sbv2
