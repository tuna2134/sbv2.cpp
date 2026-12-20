#pragma once

#include <string>
#include <vector>

#include "openjtalk_frontend.h"
#include "tokenizer.h"

namespace sbv2 {

struct JapaneseG2PResult {
    std::string norm_text;
    std::string bert_text;
    std::vector<std::string> phones;
    std::vector<int> tones;
    std::vector<int> word2ph;
};

// Reproduces Style-Bert-VITS2's Japanese g2p.py using the OpenJTalk frontend
// and the character-level BERT tokenizer.
class JapaneseG2P {
public:
    JapaneseG2P(OpenJTalkFrontend& frontend, const BertTokenizer& tokenizer);

    JapaneseG2PResult run(const std::string& text, bool is_jp_extra);

private:
    OpenJTalkFrontend& frontend_;
    const BertTokenizer& tokenizer_;
};

}  // namespace sbv2
