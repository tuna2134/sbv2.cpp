#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace sbv2 {

// Minimal BERT character tokenizer for the Japanese DeBERTa model used by
// Style-Bert-VITS2 (BertJapaneseTokenizer + CharacterTokenizer).
class BertTokenizer {
public:
    void load(const std::vector<std::string>& vocab, int pad_id, int cls_id, int sep_id,
              int unk_id, bool do_lower_case = false);

    // Returns [CLS] + tokens + [SEP].
    std::vector<int> encode(const std::string& text) const;

    // Number of tokens that CharacterTokenizer would produce for a word.
    size_t token_count(const std::string& text) const;

    static bool is_punctuation_token(const std::string& token);

    int pad_id() const { return pad_id_; }
    int cls_id() const { return cls_id_; }
    int sep_id() const { return sep_id_; }
    int unk_id() const { return unk_id_; }

private:
    std::unordered_map<std::string, int> vocab_;
    int pad_id_ = 0;
    int cls_id_ = 1;
    int sep_id_ = 2;
    int unk_id_ = 3;
    bool do_lower_case_ = false;
};

}  // namespace sbv2
