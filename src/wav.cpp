#include "wav.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>

namespace sbv2 {

std::vector<int16_t> float_to_pcm16(const std::vector<float>& samples) {
    float max_abs = 0.0f;
    for (float v : samples) max_abs = std::max(max_abs, std::fabs(v));
    std::vector<int16_t> out(samples.size());
    if (max_abs <= 0.0f) return out;
    const float gain = 32767.0f / max_abs;
    for (size_t i = 0; i < samples.size(); ++i) {
        float v = samples[i] * gain;
        v = std::max(-32768.0f, std::min(32767.0f, v));
        out[i] = static_cast<int16_t>(std::lround(v));
    }
    return out;
}

bool write_wav_pcm16(const std::string& path, const std::vector<float>& samples, int sample_rate) {
    const auto pcm = float_to_pcm16(samples);
    const uint32_t data_size = static_cast<uint32_t>(pcm.size() * sizeof(int16_t));
    const uint32_t riff_size = 36 + data_size;
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    auto write_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto write_u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    f.write("RIFF", 4);
    write_u32(riff_size);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    write_u32(16);
    write_u16(1);  // PCM
    write_u16(1);  // mono
    write_u32(static_cast<uint32_t>(sample_rate));
    write_u32(static_cast<uint32_t>(sample_rate * 2));
    write_u16(2);
    write_u16(16);
    f.write("data", 4);
    write_u32(data_size);
    f.write(reinterpret_cast<const char*>(pcm.data()), data_size);
    return static_cast<bool>(f);
}

}  // namespace sbv2
