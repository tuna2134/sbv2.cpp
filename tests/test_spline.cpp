#include <cstdio>
#include <fstream>
#include <vector>

#include "spline.h"

using namespace sbv2;

int main(int argc, char** argv) {
    const char* input_path = argc > 1 ? argv[1] : "/tmp/spline_cases.bin";
    const char* output_path = argc > 2 ? argv[2] : "/tmp/spline_cpp.bin";
    std::ifstream in(input_path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", input_path);
        return 2;
    }
    int N = 0;
    in.read(reinterpret_cast<char*>(&N), sizeof(N));
    std::vector<float> out(N);
    for (int i = 0; i < N; ++i) {
        float input, w[10], h[10], d[9];
        in.read(reinterpret_cast<char*>(&input), 4);
        in.read(reinterpret_cast<char*>(w), sizeof(w));
        in.read(reinterpret_cast<char*>(h), sizeof(h));
        in.read(reinterpret_cast<char*>(d), sizeof(d));
        out[i] = spline_inverse(input, w, h, d);
    }
    std::ofstream f(output_path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size() * 4));
    std::printf("first: %f %f %f %f %f\n", out[0], out[1], out[2], out[3], out[4]);
    return 0;
}
