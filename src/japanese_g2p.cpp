#include "japanese_g2p.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mora_table.h"
#include "normalizer.h"
#include "utf8_util.h"

namespace sbv2 {

namespace {

constexpr uint32_t kCombiningDakuten = 0x3099;
constexpr uint32_t kCombiningHandakuten = 0x309A;

bool is_punct_cp(uint32_t cp) {
    return cp == '!' || cp == '?' || cp == 0x2026 || cp == ',' || cp == '.' || cp == '\'' || cp == '-';
}

bool is_punctuation_string(const std::string& s) {
    if (s.empty()) return false;
    for (uint32_t cp : utf8_decode(s)) {
        if (!is_punct_cp(cp)) return false;
    }
    return true;
}

bool is_katakana_string(const std::string& s) {
    if (s.empty()) return false;
    for (uint32_t cp : utf8_decode(s)) {
        if (cp < 0x30A0 || cp > 0x30FF) return false;
    }
    return true;
}

std::string strip_char(const std::string& s, const std::string& needle) {
    std::string out;
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t found = s.find(needle, pos);
        if (found == std::string::npos) {
            out.append(s, pos, std::string::npos);
            break;
        }
        out.append(s, pos, found - pos);
        pos = found + needle.size();
    }
    return out;
}

std::vector<std::string> kata_to_phonemes(const std::string& yomi) {
    if (is_punctuation_string(yomi)) {
        std::vector<std::string> out;
        for (uint32_t cp : utf8_decode(yomi)) out.push_back(utf8_encode(cp));
        return out;
    }
    if (!is_katakana_string(yomi)) {
        throw std::runtime_error("Japanese G2P: reading is not katakana: " + yomi);
    }

    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < yomi.size()) {
        const MoraEntry* matched = nullptr;
        for (const auto& e : kMoraTable) {
            const size_t len = std::strlen(e.kana);
            if (yomi.compare(pos, len, e.kana) == 0) {
                matched = &e;
                pos += len;
                break;
            }
        }
        if (matched) {
            if (matched->consonant[0] != '\0') out.emplace_back(matched->consonant);
            out.emplace_back(matched->vowel);
            continue;
        }
        // Long vowel mark.
        if (yomi.compare(pos, 3, "ー") == 0) {
            if (!out.empty()) {
                out.push_back(out.back());
            } else {
                out.emplace_back("ー");
            }
            pos += 3;
            continue;
        }
        throw std::runtime_error("Japanese G2P: cannot convert kana: " + yomi);
    }
    return out;
}

bool is_vowel_phone(const std::string& p) {
    return p == "a" || p == "i" || p == "u" || p == "e" || p == "o" || p == "N";
}

void handle_long(std::vector<std::vector<std::string>>& sep_phonemes) {
    for (size_t i = 0; i < sep_phonemes.size(); ++i) {
        auto& phones = sep_phonemes[i];
        if (phones.empty()) continue;
        if (phones.front() == "ー") {
            if (i != 0 && !sep_phonemes[i - 1].empty() && is_vowel_phone(sep_phonemes[i - 1].back())) {
                phones.front() = sep_phonemes[i - 1].back();
            } else {
                phones.front() = "-";
            }
        }
        for (size_t j = 0; j < phones.size(); ++j) {
            if (phones[j] == "ー" && j > 0 && !phones[j - 1].empty()) {
                phones[j] = phones[j - 1].substr(phones[j - 1].size() - 1);
            }
        }
    }
}

// --- full-context label parsing -------------------------------------------

std::string label_p3(const std::string& label) {
    const size_t dash = label.find('-');
    if (dash == std::string::npos) return "";
    const size_t plus = label.find('+', dash + 1);
    if (plus == std::string::npos) return "";
    return label.substr(dash + 1, plus - dash - 1);
}

bool parse_int_at(const std::string& s, size_t& pos, int& value) {
    if (pos >= s.size()) return false;
    bool neg = false;
    if (s[pos] == '-') {
        neg = true;
        ++pos;
    }
    if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
    int v = 0;
    while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
        v = v * 10 + (s[pos] - '0');
        ++pos;
    }
    value = neg ? -v : v;
    return true;
}

int label_a1(const std::string& label) {
    const size_t p = label.find("/A:");
    if (p == std::string::npos) return -50;
    int v = -50;
    size_t pos = p + 3;
    return parse_int_at(label, pos, v) ? v : -50;
}

int label_a2(const std::string& label) {
    for (size_t p = label.find('+'); p != std::string::npos; p = label.find('+', p + 1)) {
        int v = 0;
        size_t q = p + 1;
        if (q < label.size() && std::isdigit(static_cast<unsigned char>(label[q]))) {
            if (parse_int_at(label, q, v) && q < label.size() && label[q] == '+') return v;
        }
    }
    return -50;
}

int label_a3(const std::string& label) {
    for (size_t p = label.find('+'); p != std::string::npos; p = label.find('+', p + 1)) {
        int v = 0;
        size_t q = p + 1;
        if (q < label.size() && std::isdigit(static_cast<unsigned char>(label[q]))) {
            if (parse_int_at(label, q, v) && q < label.size() && label[q] == '/') return v;
        }
    }
    return -50;
}

int label_e3(const std::string& label) {
    const size_t p = label.find('!');
    if (p == std::string::npos) return -50;
    int v = 0;
    size_t pos = p + 1;
    if (parse_int_at(label, pos, v) && pos < label.size() && label[pos] == '_') {
        return v;
    }
    return -50;
}

int label_f1(const std::string& label) {
    const size_t p = label.find("/F:");
    if (p == std::string::npos) return -50;
    int v = 0;
    size_t pos = p + 3;
    return parse_int_at(label, pos, v) ? v : -50;
}

bool p3_allows_accent_border(const std::string& p3) {
    if (p3 == "cl") return true;
    return p3.size() == 1 && std::string("aeiouAEIOUN").find(p3[0]) != std::string::npos;
}

std::vector<std::string> prosody_from_labels(const std::vector<std::string>& labels) {
    std::vector<std::string> phones;
    const size_t N = labels.size();
    for (size_t n = 0; n < N; ++n) {
        const std::string& lab = labels[n];
        std::string p3 = label_p3(lab);
        if (p3.size() == 1 && std::string("AEIOU").find(p3[0]) != std::string::npos) {
            p3[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(p3[0])));
        }
        if (p3 == "sil") {
            if (n == 0) {
                phones.emplace_back("^");
            } else if (n == N - 1) {
                const int e3 = label_e3(lab);
                if (e3 == 0) phones.emplace_back("$");
                else if (e3 == 1) phones.emplace_back("?");
            }
            continue;
        }
        if (p3 == "pau") {
            phones.emplace_back("_");
            continue;
        }
        phones.push_back(p3);

        const int a1 = label_a1(lab);
        const int a2 = label_a2(lab);
        const int a3 = label_a3(lab);
        const int f1 = label_f1(lab);
        const int a2_next = (n + 1 < N) ? label_a2(labels[n + 1]) : -50;
        if (a3 == 1 && a2_next == 1 && p3_allows_accent_border(p3)) {
            phones.emplace_back("#");
        } else if (a1 == 0 && a2_next == a2 + 1 && a2 != f1) {
            phones.emplace_back("]");
        } else if (a2 == 1 && a2_next == 2) {
            phones.emplace_back("[");
        }
    }
    return phones;
}

std::vector<std::pair<std::string, int>> fix_phone_tone(
    const std::vector<std::pair<std::string, int>>& phrase) {
    int first = 0;
    bool has_first = false;
    bool same = true;
    for (const auto& [_, tone] : phrase) {
        if (!has_first) {
            first = tone;
            has_first = true;
        } else if (tone != first) {
            same = false;
        }
    }
    if (!has_first) return phrase;
    if (same) {
        if (first != 0) throw std::runtime_error("unexpected accent tone");
        return phrase;
    }
    bool has0 = false, has1 = false, has_neg1 = false, other = false;
    for (const auto& [_, tone] : phrase) {
        if (tone == 0) has0 = true;
        else if (tone == 1) has1 = true;
        else if (tone == -1) has_neg1 = true;
        else other = true;
    }
    if (other) throw std::runtime_error("unexpected accent tone");
    if (has0 && has1) return phrase;
    if (has_neg1 && has0) {
        std::vector<std::pair<std::string, int>> out;
        out.reserve(phrase.size());
        for (const auto& [p, tone] : phrase) {
            out.emplace_back(p, tone == -1 ? 0 : 1);
        }
        return out;
    }
    throw std::runtime_error("unexpected accent tone");
}

std::vector<std::pair<std::string, int>> phone_tone_wo_punct(
    const std::vector<std::string>& labels) {
    const auto prosody = prosody_from_labels(labels);
    std::vector<std::pair<std::string, int>> result;
    std::vector<std::pair<std::string, int>> current;
    int current_tone = 0;
    for (size_t i = 0; i < prosody.size(); ++i) {
        const std::string& letter = prosody[i];
        if (letter == "^") {
            if (i != 0) throw std::runtime_error("unexpected '^' in prosody");
        } else if (letter == "$" || letter == "?" || letter == "_" || letter == "#") {
            const auto fixed = fix_phone_tone(current);
            result.insert(result.end(), fixed.begin(), fixed.end());
            if ((letter == "$" || letter == "?") && i + 1 != prosody.size()) {
                throw std::runtime_error("unexpected end marker in prosody");
            }
            current.clear();
            current_tone = 0;
        } else if (letter == "[") {
            ++current_tone;
        } else if (letter == "]") {
            --current_tone;
        } else {
            std::string p = (letter == "cl") ? "q" : letter;
            current.emplace_back(p, current_tone);
        }
    }
    return result;
}

std::vector<std::pair<std::string, int>> align_tones(
    const std::vector<std::string>& phones_with_punct,
    const std::vector<std::pair<std::string, int>>& phone_tone_list) {
    std::vector<std::pair<std::string, int>> result;
    size_t tone_index = 0;
    for (const auto& phone : phones_with_punct) {
        if (tone_index >= phone_tone_list.size()) {
            result.emplace_back(phone, 0);
        } else if (phone == phone_tone_list[tone_index].first) {
            result.emplace_back(phone, phone_tone_list[tone_index].second);
            ++tone_index;
        } else if (is_punctuation_string(phone)) {
            result.emplace_back(phone, 0);
        } else {
            throw std::runtime_error("Japanese G2P: phone/tone alignment failed at " + phone);
        }
    }
    return result;
}

std::vector<int> distribute_phone(int n_phone, int n_word) {
    if (n_word <= 0) {
        if (n_phone == 0) return {};
        n_word = 1;
    }
    std::vector<int> counts(static_cast<size_t>(n_word), 0);
    for (int i = 0; i < n_phone; ++i) {
        auto it = std::min_element(counts.begin(), counts.end());
        ++(*it);
    }
    return counts;
}

}  // namespace

JapaneseG2P::JapaneseG2P(OpenJTalkFrontend& frontend, const BertTokenizer& tokenizer)
    : frontend_(frontend), tokenizer_(tokenizer) {}

JapaneseG2PResult JapaneseG2P::run(const std::string& text, bool is_jp_extra) {
    JapaneseG2PResult result;
    result.norm_text = normalize_japanese_text(text);
    if (result.norm_text.empty()) {
        throw std::runtime_error("empty text after Japanese normalization");
    }

    FrontendOutput fe = frontend_.run(result.norm_text);
    if (fe.labels.size() <= 2) {
        throw std::runtime_error("OpenJTalk produced no usable labels");
    }

    std::vector<std::string> sep_text;
    std::vector<std::vector<std::string>> sep_phonemes;
    sep_text.reserve(fe.nodes.size());
    sep_phonemes.reserve(fe.nodes.size());
    for (const auto& node : fe.nodes) {
        std::string word = replace_japanese_punctuation(node.surface);
        std::string yomi = strip_char(node.pron, "\xE2\x80\x99");  // remove U+2019
        if (yomi == "、") {
            if (is_punctuation_string(word)) {
                yomi = word;
            } else {
                yomi.assign(utf8_length(word), '\'');
            }
        } else if (yomi == "？") {
            yomi = "?";
        }
        sep_text.push_back(word);
        sep_phonemes.push_back(kata_to_phonemes(yomi));
        result.bert_text += word;
    }

    handle_long(sep_phonemes);

    std::vector<std::string> phones_with_punct;
    for (const auto& phones : sep_phonemes) {
        phones_with_punct.insert(phones_with_punct.end(), phones.begin(), phones.end());
    }
    const auto phone_tone_list = phone_tone_wo_punct(fe.labels);
    const auto aligned = align_tones(phones_with_punct, phone_tone_list);

    std::vector<int> word2ph;
    word2ph.reserve(sep_text.size() + 2);
    word2ph.push_back(1);
    for (size_t i = 0; i < sep_text.size(); ++i) {
        const int word_len = static_cast<int>(tokenizer_.token_count(sep_text[i]));
        const auto dist = distribute_phone(static_cast<int>(sep_phonemes[i].size()), word_len);
        word2ph.insert(word2ph.end(), dist.begin(), dist.end());
    }
    word2ph.push_back(1);

    result.phones.emplace_back("_");
    result.tones.push_back(0);
    for (const auto& [p, tone] : aligned) {
        result.phones.push_back(p);
        result.tones.push_back(tone);
    }
    result.phones.emplace_back("_");
    result.tones.push_back(0);
    result.word2ph = std::move(word2ph);

    if (static_cast<int>(result.phones.size()) !=
        std::accumulate(result.word2ph.begin(), result.word2ph.end(), 0)) {
        throw std::runtime_error("Japanese G2P: word2ph sum does not match phone count");
    }
    if (!is_jp_extra) {
        for (auto& p : result.phones) {
            if (p == "N") p = "n";
        }
    }
    return result;
}

}  // namespace sbv2
