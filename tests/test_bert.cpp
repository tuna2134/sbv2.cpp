#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "bert.h"

using namespace sbv2;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <bert.gguf> <text> [out.bin]\n", argv[0]);
        return 2;
    }
    BertModel bert;
    bert.load(argv[1]);
    const auto ids = bert.tokenizer().encode(argv[2]);
    std::printf("tokens:");
    for (int id : ids) std::printf(" %d", id);
    std::printf("\n");
    const auto h = bert.forward(ids, 4);
    const int H = bert.config().hidden_size;
    std::printf("hidden: T=%zu H=%d first:", h.size() / H, H);
    for (int i = 0; i < 8 && i < static_cast<int>(h.size()); ++i) std::printf(" %.6f", h[i]);
    std::printf("\n");
    if (argc > 3) {
        std::ofstream f(argv[3], std::ios::binary);
        const int t = static_cast<int>(ids.size());
        f.write(reinterpret_cast<const char*>(&t), sizeof(t));
        f.write(reinterpret_cast<const char*>(&H), sizeof(H));
        f.write(reinterpret_cast<const char*>(h.data()), h.size() * sizeof(float));
    }
    return 0;
}
