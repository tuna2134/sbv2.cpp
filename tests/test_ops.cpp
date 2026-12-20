#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>

#include "ggml_ops.h"

using namespace sbv2;

static bool near(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

int main() {
    ggml_init_params params{};
    params.mem_size = 16 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    ggml_context* ctx = ggml_init(params);
    if (!ctx) {
        std::fprintf(stderr, "ggml_init failed\n");
        return 1;
    }

    GgmlOps ops(2);

    // linear: W = [[1,2],[3,4]] (out=2, in=2), x = [[1,2],[3,4]]
    // expected y = x * W^T = [[5,11],[11,25]]
    ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
    float wdata[4] = {1, 2, 3, 4};  // ggml [in, out]: column out0=[1,2], out1=[3,4]
    std::memcpy(w->data, wdata, sizeof(wdata));
    std::vector<float> x = {1, 2, 3, 4};
    auto y = ops.linear(w, nullptr, x, 2, 2, 2);
    bool ok = y.size() == 4 && near(y[0], 5) && near(y[1], 11) && near(y[2], 11) && near(y[3], 25);
    std::printf("linear: %s (%f %f %f %f)\n", ok ? "PASS" : "FAIL", y[0], y[1], y[2], y[3]);

    // conv1d: cin=1, cout=1, k=3, w=[1,2,3], x=[1,2,3,4], pad=1
    // expected [4, 10, 16, 22]?  y[0]=1*0+2*1+3*2=8, y[1]=1*1+2*2+3*3=14,
    // y[2]=1*2+2*3+3*4=20, y[3]=1*3+2*4+3*0=11
    ggml_tensor* cw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 1, 1);
    float cwdata[3] = {1, 2, 3};
    std::memcpy(cw->data, cwdata, sizeof(cwdata));
    std::vector<float> cx = {1, 2, 3, 4};
    auto cy = ops.conv1d(cw, nullptr, cx, 4, 1, 1, 3, 1, 1, 1);
    bool cok = cy.size() == 4 && near(cy[0], 8) && near(cy[1], 14) && near(cy[2], 20) && near(cy[3], 11);
    std::printf("conv1d: %s (%f %f %f %f)\n", cok ? "PASS" : "FAIL", cy[0], cy[1], cy[2], cy[3]);

    // multi-channel conv1d: cin=2, cout=2, k=3, pad=1
    ggml_tensor* cw2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 2, 2);
    float cw2data[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    std::memcpy(cw2->data, cw2data, sizeof(cw2data));
    std::vector<float> cx2 = {1, 5, 2, 6, 3, 7, 4, 8};
    auto cy2 = ops.conv1d(cw2, nullptr, cx2, 4, 2, 2, 3, 1, 1, 1);
    bool c2ok = cy2.size() == 8 && near(cy2[0], 5) && near(cy2[1], 2) && near(cy2[2], 7) &&
                near(cy2[3], 3) && near(cy2[4], 9) && near(cy2[5], 4) && near(cy2[6], 11) &&
                near(cy2[7], 0);
    std::printf("conv1d multi: %s (", c2ok ? "PASS" : "FAIL");
    for (float v : cy2) std::printf(" %g", v);
    std::printf(" )\n");

    // conv_transpose1d: cin=1, cout=1, k=2, stride=2, pad=0, w=[1,2], x=[1,2]
    // full = [1,2,2,4]?  y[0]=x0*w0=1, y[1]=x0*w1=2, y[2]=x1*w0=2, y[3]=x1*w1=4
    ggml_tensor* tw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, 1, 1);
    float twdata[2] = {1, 2};
    std::memcpy(tw->data, twdata, sizeof(twdata));
    std::vector<float> tx = {1, 2};
    auto ty = ops.conv_transpose1d(tw, nullptr, tx, 2, 1, 1, 2, 2, 0);
    bool tok = ty.size() == 4 && near(ty[0], 1) && near(ty[1], 2) && near(ty[2], 2) && near(ty[3], 4);
    std::printf("conv_transpose1d: %s (%f %f %f %f)\n", tok ? "PASS" : "FAIL", ty[0], ty[1], ty[2], ty[3]);

    // multi-channel transposed conv with padding: cin=2, cout=2, k=4, stride=2, pad=1
    ggml_tensor* tw2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, 2);
    float tw2data[16] = {0};
    tw2data[0] = 1;   // w[k=0, oc=0, ic=0]
    tw2data[13] = 1;  // w[k=1, oc=1, ic=1]
    std::memcpy(tw2->data, tw2data, sizeof(tw2data));
    std::vector<float> tx2 = {1, 3, 2, 4};
    auto ty2 = ops.conv_transpose1d(tw2, nullptr, tx2, 2, 2, 2, 4, 2, 1);
    bool t2ok = ty2.size() == 8 && near(ty2[0], 0) && near(ty2[1], 3) && near(ty2[2], 2) &&
                near(ty2[3], 0) && near(ty2[4], 0) && near(ty2[5], 4) && near(ty2[6], 0) &&
                near(ty2[7], 0);
    std::printf("conv_transpose1d multi: %s (", t2ok ? "PASS" : "FAIL");
    for (float v : ty2) std::printf(" %g", v);
    std::printf(" )\n");

    ggml_free(ctx);
    return (ok && cok && c2ok && tok && t2ok) ? 0 : 1;
}
