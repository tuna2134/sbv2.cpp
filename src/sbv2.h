#pragma once

#include <memory>
#include <string>
#include <vector>

#include "bert.h"
#include "vits.h"

namespace sbv2 {

struct EngineOptions {
    std::string vits_gguf;
    std::string bert_gguf;
    std::string openjtalk_dict;
    int n_threads = 4;
};

class TTS {
public:
    TTS();
    ~TTS();
    TTS(const TTS&) = delete;
    TTS& operator=(const TTS&) = delete;

    void load(const EngineOptions& options);

    // Text -> mono float audio in [-1, 1] at config().sample_rate.
    std::vector<float> synthesize(const std::string& text,
                                  const SynthesisParams& params = SynthesisParams(),
                                  int style_id = 0,
                                  float style_weight = 1.0f);

    const VitsConfig& config() const { return vits_.config(); }
    const BertConfig& bert_config() const { return bert_.config(); }
    int style_id(const std::string& name) const;
    int speaker_id(const std::string& name) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    // Kept as members so that config()/style_id() can stay inline-friendly.
    VitsModel vits_;
    BertModel bert_;
};

}  // namespace sbv2
