#pragma once

#include <string>

namespace sbv2 {

// Japanese text normalization compatible with Style-Bert-VITS2's
// nlp/japanese/normalizer.py (NFKC, number reading, punctuation mapping and
// character filtering).
std::string normalize_japanese_text(const std::string& text);

// Replacement used by g2p.py for OpenJTalk surfaces / punctuation.
std::string replace_japanese_punctuation(const std::string& text);

}  // namespace sbv2
