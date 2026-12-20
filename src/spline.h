#pragma once

namespace sbv2 {

// Inverse of the piecewise rational-quadratic spline used by Style-Bert-VITS2's
// SDP ConvFlow (tails="linear", min_bin_width=min_bin_height=min_derivative=1e-3).
float spline_inverse(float input, const float* unnormalized_widths,
                     const float* unnormalized_heights,
                     const float* unnormalized_derivatives,
                     int num_bins = 10, float tail_bound = 5.0f,
                     float min_bin_width = 1e-3f, float min_bin_height = 1e-3f,
                     float min_derivative = 1e-3f);

}  // namespace sbv2
