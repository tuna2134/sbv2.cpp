#include <chrono>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "sbv2.h"
#include "wav.h"

#ifndef SBV2_VERSION
#define SBV2_VERSION "0.1.0"
#endif

using namespace sbv2;

static void usage() {
    std::fprintf(stderr,
                 "sbv2-cli %s\n"
                 "\n"
                 "usage:\n"
                 "  sbv2-cli --vits model.gguf --bert bert.gguf --dict open_jtalk_dict \\\n"
                 "           --text \"こんにちは\" --out out.wav [options]\n"
                 "\n"
                 "options:\n"
                 "  --text TEXT          text to synthesize\n"
                 "  --text-file FILE     read text from a UTF-8 file\n"
                 "  --out FILE           output WAV (mono 16-bit PCM)\n"
                 "  --style NAME         style name (default: first style)\n"
                 "  --style-id ID        style id\n"
                 "  --style-weight F     style interpolation weight (default 1.0)\n"
                 "  --speaker NAME|ID    speaker name or id (default 0)\n"
                 "  --sdp-ratio F        SDP/DP mix (default 0.2)\n"
                 "  --noise F            sampling noise (default 0.6)\n"
                 "  --noise-w F          duration sampling noise (default 0.8)\n"
                 "  --length F           length scale (default 1.0)\n"
                 "  --seed N             RNG seed (0 = random)\n"
                 "  --threads N          CPU threads (default 4)\n"
                 "  --list-styles        print style names and exit\n"
                 "  --list-speakers      print speaker names and exit\n"
                 "  --version            print version\n",
                 SBV2_VERSION);
}

static std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int main(int argc, char** argv) {
    std::string vits_path, bert_path, dict_path, text, text_file, out_path, style_name, speaker_arg;
    int style_id = -1;
    float style_weight = 1.0f;
    SynthesisParams params;
    EngineOptions options;
    bool list_styles = false, list_speakers = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            usage();
            return 0;
        } else if (arg == "--version") {
            std::printf("sbv2-cli %s\n", SBV2_VERSION);
            return 0;
        } else if (arg == "--vits") {
            vits_path = need("--vits");
        } else if (arg == "--bert") {
            bert_path = need("--bert");
        } else if (arg == "--dict") {
            dict_path = need("--dict");
        } else if (arg == "--text") {
            text = need("--text");
        } else if (arg == "--text-file") {
            text_file = need("--text-file");
        } else if (arg == "--out") {
            out_path = need("--out");
        } else if (arg == "--style") {
            style_name = need("--style");
        } else if (arg == "--style-id") {
            style_id = std::stoi(need("--style-id"));
        } else if (arg == "--style-weight") {
            style_weight = std::stof(need("--style-weight"));
        } else if (arg == "--speaker") {
            speaker_arg = need("--speaker");
        } else if (arg == "--sdp-ratio") {
            params.sdp_ratio = std::stof(need("--sdp-ratio"));
        } else if (arg == "--noise") {
            params.noise = std::stof(need("--noise"));
        } else if (arg == "--noise-w") {
            params.noise_scale_w = std::stof(need("--noise-w"));
        } else if (arg == "--length") {
            params.length = std::stof(need("--length"));
        } else if (arg == "--seed") {
            params.seed = static_cast<unsigned int>(std::stoul(need("--seed")));
        } else if (arg == "--threads") {
            options.n_threads = std::stoi(need("--threads"));
        } else if (arg == "--list-styles") {
            list_styles = true;
        } else if (arg == "--list-speakers") {
            list_speakers = true;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
            usage();
            return 2;
        }
    }

    if (vits_path.empty() || bert_path.empty() || dict_path.empty()) {
        usage();
        return 2;
    }
    if (!text_file.empty()) text = read_file(text_file);
    if (text.empty() && !list_styles && !list_speakers) {
        std::fprintf(stderr, "no input text (use --text or --text-file)\n");
        return 2;
    }
    if (out_path.empty() && !list_styles && !list_speakers) {
        std::fprintf(stderr, "no output file (use --out)\n");
        return 2;
    }

    try {
        TTS tts;
        options.vits_gguf = vits_path;
        options.bert_gguf = bert_path;
        options.openjtalk_dict = dict_path;
        auto t0 = std::chrono::steady_clock::now();
        tts.load(options);
        auto t1 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "model loaded in %.2f s\n",
                     std::chrono::duration<double>(t1 - t0).count());

        if (list_styles) {
            for (size_t i = 0; i < tts.config().style_names.size(); ++i) {
                std::printf("%zu\t%s\n", i, tts.config().style_names[i].c_str());
            }
            return 0;
        }
        if (list_speakers) {
            for (size_t i = 0; i < tts.config().speaker_names.size(); ++i) {
                std::printf("%zu\t%s\n", i, tts.config().speaker_names[i].c_str());
            }
            return 0;
        }

        if (!style_name.empty()) style_id = tts.style_id(style_name);
        if (style_id < 0) style_id = 0;
        if (!speaker_arg.empty()) {
            bool numeric = true;
            for (char c : speaker_arg) {
                if (!std::isdigit(static_cast<unsigned char>(c))) {
                    numeric = false;
                    break;
                }
            }
            params.speaker_id = numeric ? std::stoi(speaker_arg) : tts.speaker_id(speaker_arg);
        }

        auto t2 = std::chrono::steady_clock::now();
        auto audio = tts.synthesize(text, params, style_id, style_weight);
        auto t3 = std::chrono::steady_clock::now();
        const double seconds = static_cast<double>(audio.size()) / tts.config().sample_rate;
        std::fprintf(stderr, "synthesized %.2f s of audio in %.2f s (%zu samples)\n", seconds,
                     std::chrono::duration<double>(t3 - t2).count(), audio.size());
        if (!write_wav_pcm16(out_path, audio, tts.config().sample_rate)) {
            std::fprintf(stderr, "failed to write %s\n", out_path.c_str());
            return 1;
        }
        std::fprintf(stderr, "wrote %s\n", out_path.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
