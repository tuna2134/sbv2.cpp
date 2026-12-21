#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bert.h"
#include "vits.h"

namespace sbv2 {

// Non-owning view of a binary GGUF buffer.  The memory only has to remain
// valid until TTS::load() returns; the model is copied into its own weight
// buffers during loading.
struct ByteView {
    const uint8_t* data = nullptr;
    size_t size = 0;

    ByteView() = default;
    ByteView(const uint8_t* data_, size_t size_) : data(data_), size(size_) {}
    ByteView(const std::vector<uint8_t>& bytes) : data(bytes.data()), size(bytes.size()) {}

    bool empty() const { return data == nullptr || size == 0; }
};

struct EngineOptions {
    std::string vits_gguf;
    std::string bert_gguf;
    // If non-empty, loaded from memory and takes precedence over the path.
    ByteView vits_gguf_bytes;
    ByteView bert_gguf_bytes;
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
