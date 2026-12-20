#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "japanese_g2p.h"
#include "openjtalk_frontend.h"
#include "tokenizer.h"

using namespace sbv2;

static std::vector<std::string> read_lines(const std::string& path) {
    std::ifstream f(path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(line);
    }
    if (!lines.empty() && lines.back().empty()) lines.pop_back();
    return lines;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <openjtalk_dict_dir> <vocab.txt> [text...]\n", argv[0]);
        return 2;
    }
    OpenJTalkFrontend frontend;
    frontend.load(argv[1]);
    BertTokenizer tokenizer;
    tokenizer.load(read_lines(argv[2]), 0, 1, 2, 3, false);
    JapaneseG2P g2p(frontend, tokenizer);
    std::vector<std::string> texts;
    for (int i = 3; i < argc; ++i) texts.emplace_back(argv[i]);
    if (texts.empty()) texts = {"こんにちは、世界。", "私はそう思う!って感じ?", "今日はいい天気ですね。"};
    for (const auto& text : texts) {
        try {
            auto r = g2p.run(text, true);
            std::printf("text: %s\nnorm: %s\nbert: %s\nphones(%zu):", text.c_str(), r.norm_text.c_str(),
                        r.bert_text.c_str(), r.phones.size());
            for (const auto& p : r.phones) std::printf(" %s", p.c_str());
            std::printf("\ntones:");
            for (int t : r.tones) std::printf(" %d", t);
            std::printf("\nword2ph(%zu):", r.word2ph.size());
            for (int w : r.word2ph) std::printf(" %d", w);
            std::printf("\n");
        } catch (const std::exception& e) {
            std::printf("ERROR: %s\n", e.what());
        }
    }
    return 0;
}
