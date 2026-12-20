#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "vits.h"

using namespace sbv2;

static std::vector<int32_t> read_i32(std::ifstream& f, int n) {
    std::vector<int32_t> v(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(int32_t)));
    return v;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <vits.gguf> <input.bin> <out.f32>\n", argv[0]);
        return 2;
    }
    std::ifstream in(argv[2], std::ios::binary);
    if (!in) return 2;
    int32_t T = 0;
    in.read(reinterpret_cast<char*>(&T), sizeof(T));
    auto phone_ids = read_i32(in, T);
    auto tone_ids = read_i32(in, T);
    auto lang_ids = read_i32(in, T);
    std::vector<float> bert(static_cast<size_t>(T) * 1024);
    in.read(reinterpret_cast<char*>(bert.data()), static_cast<std::streamsize>(bert.size() * sizeof(float)));
    std::vector<float> style(256);
    in.read(reinterpret_cast<char*>(style.data()), 256 * sizeof(float));
    int32_t speaker = 0;
    in.read(reinterpret_cast<char*>(&speaker), sizeof(speaker));
    float sdp_ratio = 0.2f, noise = 0.0f, noise_w = 0.0f, length = 1.0f;
    uint32_t seed = 0;
    in.read(reinterpret_cast<char*>(&sdp_ratio), 4);
    in.read(reinterpret_cast<char*>(&noise), 4);
    in.read(reinterpret_cast<char*>(&noise_w), 4);
    in.read(reinterpret_cast<char*>(&length), 4);
    in.read(reinterpret_cast<char*>(&seed), 4);

    std::vector<int> p(phone_ids.begin(), phone_ids.end());
    std::vector<int> t(tone_ids.begin(), tone_ids.end());
    std::vector<int> l(lang_ids.begin(), lang_ids.end());
    SynthesisParams params;
    params.sdp_ratio = sdp_ratio;
    params.noise = noise;
    params.noise_scale_w = noise_w;
    params.length = length;
    params.seed = seed;
    params.speaker_id = speaker;

    VitsModel model;
    model.load(argv[1]);
    auto audio = model.synthesize(p, t, l, bert, style, params);
    std::printf("audio samples: %zu first: %f %f %f min/max:", audio.size(), audio[0], audio[1], audio[2]);
    float mn = audio[0], mx = audio[0];
    for (float v : audio) {
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    std::printf(" %f %f\n", mn, mx);
    std::ofstream out(argv[3], std::ios::binary);
    out.write(reinterpret_cast<const char*>(audio.data()), static_cast<std::streamsize>(audio.size() * sizeof(float)));
    return 0;
}
