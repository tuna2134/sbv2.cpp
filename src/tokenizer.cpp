#include "tokenizer.h"

#include <cctype>

#include "utf8_util.h"

namespace sbv2 {

void BertTokenizer::load(const std::vector<std::string>& vocab, int pad_id, int cls_id, int sep_id,
                         int unk_id, bool do_lower_case) {
    vocab_.clear();
    vocab_.reserve(vocab.size());
    for (size_t i = 0; i < vocab.size(); ++i) {
        vocab_.emplace(vocab[i], static_cast<int>(i));
    }
    pad_id_ = pad_id;
    cls_id_ = cls_id;
    sep_id_ = sep_id;
    unk_id_ = unk_id;
    do_lower_case_ = do_lower_case;
}

std::vector<int> BertTokenizer::encode(const std::string& text) const {
    std::vector<int> ids;
    ids.push_back(cls_id_);
    const std::string normalized = utf8_nfkc(text);
    for (uint32_t cp : utf8_decode(normalized)) {
        if (utf8_is_space(cp)) continue;
        if (do_lower_case_ && cp >= 'A' && cp <= 'Z') {
            cp = cp - 'A' + 'a';
        }
        const std::string token = utf8_encode(cp);
        auto it = vocab_.find(token);
        ids.push_back(it == vocab_.end() ? unk_id_ : it->second);
    }
    ids.push_back(sep_id_);
    return ids;
}

size_t BertTokenizer::token_count(const std::string& text) const {
    const std::string normalized = utf8_nfkc(text);
    size_t n = 0;
    for (uint32_t cp : utf8_decode(normalized)) {
        if (!utf8_is_space(cp)) ++n;
    }
    return n;
}

bool BertTokenizer::is_punctuation_token(const std::string& token) {
    return token == "!" || token == "?" || token == "…" || token == "," ||
           token == "." || token == "'" || token == "-";
}

}  // namespace sbv2
