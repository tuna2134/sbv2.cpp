#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "sbv2.h"
#include "wav.h"

namespace {

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open: " + path);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f),
                                std::istreambuf_iterator<char>());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr,
                     "usage: %s <vits.gguf> <bert.gguf> <openjtalk_dict> <text> <out.wav>\n",
                     argv[0]);
        return 2;
    }

    // The byte buffers only need to stay alive until TTS::load() returns.
    // TTS copies the weights into its own ggml backend buffers during load.
    std::vector<uint8_t> vits_bytes = read_file(argv[1]);
    std::vector<uint8_t> bert_bytes = read_file(argv[2]);

    sbv2::EngineOptions options;
    options.vits_gguf_bytes = vits_bytes;  // implicit ByteView from std::vector<uint8_t>
    options.bert_gguf_bytes = bert_bytes;
    options.openjtalk_dict = argv[3];
    options.n_threads = 4;

    sbv2::TTS tts;
    tts.load(options);
    vits_bytes.clear();
    vits_bytes.shrink_to_fit();
    bert_bytes.clear();
    bert_bytes.shrink_to_fit();

    sbv2::SynthesisParams params;
    params.noise = 0.0f;
    params.noise_scale_w = 0.0f;
    params.seed = 1234;
    const auto audio = tts.synthesize(argv[4], params, 0, 1.0f);
    sbv2::write_wav_pcm16(argv[5], audio, tts.config().sample_rate);
    std::printf("wrote %s (%zu samples)\n", argv[5], audio.size());
    return 0;
}
