#include "sbv2.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "japanese_g2p.h"
#include "openjtalk_frontend.h"
#include "tokenizer.h"

namespace sbv2 {

struct TTS::Impl {
    OpenJTalkFrontend frontend;
    std::unique_ptr<JapaneseG2P> g2p;
    int n_threads = 4;
    bool loaded = false;
};

TTS::TTS() : impl_(new Impl()) {}
TTS::~TTS() = default;

void TTS::load(const EngineOptions& options) {
    const bool has_vits_bytes = !options.vits_gguf_bytes.empty();
    const bool has_bert_bytes = !options.bert_gguf_bytes.empty();
    if ((!has_vits_bytes && options.vits_gguf.empty()) ||
        (!has_bert_bytes && options.bert_gguf.empty()) ||
        options.openjtalk_dict.empty()) {
        throw std::runtime_error(
            "TTS::load requires VITS/BERT model data (path or bytes) and openjtalk_dict");
    }
    impl_->frontend.load(options.openjtalk_dict);
    impl_->n_threads = options.n_threads > 0 ? options.n_threads : 4;
    if (has_bert_bytes) {
        bert_.load_from_buffer(options.bert_gguf_bytes.data, options.bert_gguf_bytes.size);
    } else {
        bert_.load(options.bert_gguf);
    }
    if (has_vits_bytes) {
        vits_.load_from_buffer(options.vits_gguf_bytes.data, options.vits_gguf_bytes.size,
                               impl_->n_threads);
    } else {
        vits_.load(options.vits_gguf, impl_->n_threads);
    }
    impl_->g2p = std::make_unique<JapaneseG2P>(impl_->frontend, bert_.tokenizer());
    impl_->loaded = true;
}

int TTS::style_id(const std::string& name) const {
    const auto& map = vits_.config().style_to_id;
    auto it = map.find(name);
    if (it == map.end()) throw std::runtime_error("unknown style: " + name);
    return it->second;
}

int TTS::speaker_id(const std::string& name) const {
    const auto& map = vits_.config().speaker_to_id;
    auto it = map.find(name);
    if (it == map.end()) throw std::runtime_error("unknown speaker: " + name);
    return it->second;
}

std::vector<float> TTS::synthesize(const std::string& text, const SynthesisParams& params,
                                   int style_id_value, float style_weight) {
    if (!impl_->loaded) throw std::runtime_error("TTS model is not loaded");
    const VitsConfig& cfg = vits_.config();

    const bool profile = std::getenv("SBV2_PROFILE") != nullptr;
    auto now = []() { return std::chrono::steady_clock::now(); };
    const auto t_g2p0 = now();
    JapaneseG2PResult g = impl_->g2p->run(text, cfg.is_jp_extra);
    const auto t_g2p1 = now();

    std::vector<int> phone_ids;
    std::vector<int> tone_ids;
    std::vector<int> lang_ids;
    phone_ids.reserve(g.phones.size());
    tone_ids.reserve(g.phones.size());
    lang_ids.reserve(g.phones.size());
    for (size_t i = 0; i < g.phones.size(); ++i) {
        auto it = cfg.symbol_to_id.find(g.phones[i]);
        if (it == cfg.symbol_to_id.end()) {
            throw std::runtime_error("phone not in model symbol table: " + g.phones[i]);
        }
        phone_ids.push_back(it->second);
        tone_ids.push_back(g.tones[i] + cfg.tone_start);
        lang_ids.push_back(cfg.language_id);
    }

    std::vector<int> word2ph = g.word2ph;
    if (cfg.add_blank) {
        std::vector<int> p2, t2, l2;
        p2.reserve(phone_ids.size() * 2 + 1);
        t2.reserve(phone_ids.size() * 2 + 1);
        l2.reserve(phone_ids.size() * 2 + 1);
        p2.push_back(0);
        t2.push_back(0);
        l2.push_back(0);
        for (size_t i = 0; i < phone_ids.size(); ++i) {
            p2.push_back(phone_ids[i]);
            t2.push_back(tone_ids[i]);
            l2.push_back(lang_ids[i]);
            p2.push_back(0);
            t2.push_back(0);
            l2.push_back(0);
        }
        phone_ids.swap(p2);
        tone_ids.swap(t2);
        lang_ids.swap(l2);
        for (int& n : word2ph) n *= 2;
        if (!word2ph.empty()) word2ph[0] += 1;
    }

    const auto token_ids = bert_.tokenizer().encode(g.bert_text);
    if (token_ids.size() != word2ph.size()) {
        throw std::runtime_error("BERT token count does not match word2ph");
    }
    const auto bert_features = bert_.extract_phone_features(token_ids, word2ph, impl_->n_threads);
    const auto t_bert1 = now();
    const auto style = vits_.style_vector(style_id_value, style_weight);
    auto audio = vits_.synthesize(phone_ids, tone_ids, lang_ids, bert_features, style, params);
    const auto t_vits1 = now();
    if (profile) {
        std::fprintf(stderr, "[profile] g2p=%.3f s  bert=%.3f s  vits=%.3f s\n",
                     std::chrono::duration<double>(t_g2p1 - t_g2p0).count(),
                     std::chrono::duration<double>(t_bert1 - t_g2p1).count(),
                     std::chrono::duration<double>(t_vits1 - t_bert1).count());
    }
    return audio;
}

}  // namespace sbv2
