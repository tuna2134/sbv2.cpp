#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sbv2 {

// Writes mono 16-bit PCM.  Like Style-Bert-VITS2's convert_to_16_bit_wav,
// the waveform is normalized to full scale before quantization.
bool write_wav_pcm16(const std::string& path, const std::vector<float>& samples, int sample_rate);

std::vector<int16_t> float_to_pcm16(const std::vector<float>& samples);

}  // namespace sbv2
