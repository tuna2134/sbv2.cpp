#include "normalizer.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <vector>

#include "utf8_util.h"

namespace sbv2 {

namespace {

const char* const kDigitsKanji[] = {"零", "一", "二", "三", "四", "五", "六", "七", "八", "九"};
const char* const kHighUnits[] = {
    "", "万", "億", "兆", "京", "垓", "秭", "穣", "溝", "澗", "正", "載", "極",
};

bool is_ascii_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }

std::string digits_to_kanji(const std::string& digits) {
    size_t start = 0;
    while (start + 1 < digits.size() && digits[start] == '0') ++start;
    std::string s = digits.substr(start);
    if (s.empty()) return "零";
    bool all_zero = true;
    for (char c : s) {
        if (c != '0') {
            all_zero = false;
            break;
        }
    }
    if (all_zero) return "零";

    // Split into 4-digit groups from the least significant side.
    std::vector<int> chunks;
    for (int end = static_cast<int>(s.size()); end > 0; end -= 4) {
        const int begin = std::max(0, end - 4);
        chunks.push_back(std::stoi(s.substr(begin, end - begin)));
    }

    std::string out;
    for (int ci = static_cast<int>(chunks.size()) - 1; ci >= 0; --ci) {
        const int chunk = chunks[ci];
        if (chunk == 0) continue;
        const int d[4] = {chunk / 1000, (chunk / 100) % 10, (chunk / 10) % 10, chunk % 10};
        const char* const units[3] = {"千", "百", "十"};
        for (int p = 0; p < 4; ++p) {
            if (d[p] == 0) continue;
            if (!(d[p] == 1 && p < 3)) {
                out += kDigitsKanji[d[p]];
            }
            if (p < 3) out += units[p];
        }
        if (ci < static_cast<int>(sizeof(kHighUnits) / sizeof(kHighUnits[0]))) {
            out += kHighUnits[ci];
        }
    }
    return out;
}

std::string number_to_kanji(const std::string& number) {
    const size_t dot = number.find('.');
    const std::string int_part = dot == std::string::npos ? number : number.substr(0, dot);
    std::string out = digits_to_kanji(int_part.empty() ? "0" : int_part);
    if (dot != std::string::npos) {
        out += "点";
        for (size_t i = dot + 1; i < number.size(); ++i) {
            if (number[i] >= '0' && number[i] <= '9') {
                out += kDigitsKanji[number[i] - '0'];
            }
        }
    }
    return out;
}

std::vector<uint32_t> remove_thousands_commas(const std::vector<uint32_t>& cps) {
    std::vector<uint32_t> out;
    out.reserve(cps.size());
    size_t i = 0;
    while (i < cps.size()) {
        if (!is_ascii_digit(cps[i])) {
            out.push_back(cps[i++]);
            continue;
        }
        size_t j = i;
        std::string digits;
        bool saw_comma = false;
        bool valid = true;
        while (j < cps.size() && (is_ascii_digit(cps[j]) || cps[j] == ',')) {
            if (cps[j] == ',') {
                saw_comma = true;
                const size_t after = j + 1;
                if (after + 3 > cps.size() ||
                    !is_ascii_digit(cps[after]) || !is_ascii_digit(cps[after + 1]) ||
                    !is_ascii_digit(cps[after + 2]) ||
                    (after + 3 < cps.size() && is_ascii_digit(cps[after + 3]))) {
                    valid = false;
                }
            } else {
                digits.push_back(static_cast<char>(cps[j]));
            }
            ++j;
        }
        if (saw_comma && valid && digits.size() > 3) {
            for (char c : digits) out.push_back(static_cast<uint32_t>(c));
        } else {
            out.insert(out.end(), cps.begin() + static_cast<std::ptrdiff_t>(i),
                       cps.begin() + static_cast<std::ptrdiff_t>(j));
        }
        i = j;
    }
    return out;
}

const char* currency_word(uint32_t cp) {
    switch (cp) {
        case '$': return "ドル";
        case 0x00A5:  // ¥
        case 0xFFE5:  // ￥
            return "円";
        case 0x00A3:  // £
            return "ポンド";
        case 0x20AC:  // €
            return "ユーロ";
        default: return nullptr;
    }
}

bool is_allowed_char(uint32_t cp) {
    if (cp == '!' || cp == '?' || cp == 0x2026 || cp == ',' || cp == '.' || cp == '\'' || cp == '-') return true;
    if (cp >= 'A' && cp <= 'Z') return true;
    if (cp >= 'a' && cp <= 'z') return true;
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true;
    if (cp >= 0xFF41 && cp <= 0xFF5A) return true;
    if (cp >= 0x3040 && cp <= 0x309F) return true;
    if (cp >= 0x30A0 && cp <= 0x30FF) return true;
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true;
    if (cp >= 0x3400 && cp <= 0x4DBF) return true;
    if (cp == 0x3005) return true;
    if (cp >= 0x0370 && cp <= 0x03FF) return true;
    if (cp >= 0x1F00 && cp <= 0x1FFF) return true;
    return false;
}

bool map_single_punctuation(uint32_t cp, std::string& out) {
    switch (cp) {
        case 0x3002: out = "."; return true;       // 。
        case 0x3001: out = ","; return true;       // 、
        case 0xFF1A: out = ","; return true;       // ：
        case 0xFF1B: out = ","; return true;       // ；
        case 0xFF0C: out = ","; return true;       // ，
        case 0xFF01: out = "!"; return true;       // ！
        case 0xFF1F: out = "?"; return true;       // ？
        case '\n': out = "."; return true;
        case 0xFF0E: out = "."; return true;       // ．
        case 0x2026: out = "..."; return true;     // …
        case 0x00B7: out = ","; return true;       // ·
        case 0x30FB: out = ","; return true;       // ・
        case '$': out = "."; return true;
        case '"': out = "'"; return true;
        case '(': out = "'"; return true;
        case ')': out = "'"; return true;
        case '[': out = "'"; return true;
        case ']': out = "'"; return true;
        case 0x201C: out = "'"; return true;       // “
        case 0x201D: out = "'"; return true;       // ”
        case 0x2018: out = "'"; return true;       // ‘
        case 0x2019: out = "'"; return true;       // ’
        case 0x300C: out = "'"; return true;       // 「
        case 0x300D: out = "'"; return true;       // 」
        case 0x300A: out = "'"; return true;       // 《
        case 0x300B: out = "'"; return true;       // 》
        case 0x3010: out = "'"; return true;       // 【
        case 0x3011: out = "'"; return true;       // 】
        case 0x02D7: out = "-"; return true;
        case 0x2010: out = "-"; return true;
        case 0x2012: out = "-"; return true;
        case 0x2013: out = "-"; return true;
        case 0x2014: out = "-"; return true;
        case 0x2015: out = "-"; return true;
        case 0x2043: out = "-"; return true;
        case 0x2212: out = "-"; return true;
        case 0x23AF: out = "-"; return true;
        case 0x23E4: out = "-"; return true;
        case 0x2500: out = "-"; return true;
        case 0x2501: out = "-"; return true;
        case 0x2E3A: out = "-"; return true;
        case 0x2E3B: out = "-"; return true;
        default: return false;
    }
}

std::string join_codepoints(const std::vector<uint32_t>& cps) {
    std::string s;
    for (uint32_t cp : cps) s += utf8_encode(cp);
    return s;
}

}  // namespace

std::string normalize_japanese_text(const std::string& text) {
    std::vector<uint32_t> cps = utf8_decode(utf8_nfkc(text));

    // Remove thousands separators (1,100 -> 1100).
    cps = remove_thousands_commas(cps);

    // Convert currency and plain numbers.
    std::vector<uint32_t> after_numbers;
    for (size_t i = 0; i < cps.size();) {
        const char* currency = currency_word(cps[i]);
        if (currency) {
            size_t j = i + 1;
            std::string num;
            bool saw_digit = false;
            while (j < cps.size() && (is_ascii_digit(cps[j]) || cps[j] == '.')) {
                if (is_ascii_digit(cps[j])) saw_digit = true;
                num.push_back(static_cast<char>(cps[j]));
                ++j;
            }
            // The regex requires the match to end with a digit.
            while (!num.empty() && num.back() == '.') {
                num.pop_back();
                --j;
            }
            if (saw_digit && !num.empty()) {
                const std::string k = number_to_kanji(num) + currency;
                for (uint32_t cp : utf8_decode(k)) after_numbers.push_back(cp);
                i = j;
                continue;
            }
        }
        if (is_ascii_digit(cps[i])) {
            size_t j = i;
            std::string num;
            while (j < cps.size() && is_ascii_digit(cps[j])) {
                num.push_back(static_cast<char>(cps[j]));
                ++j;
            }
            if (j < cps.size() && cps[j] == '.') {
                size_t k = j + 1;
                if (k < cps.size() && is_ascii_digit(cps[k])) {
                    num.push_back('.');
                    while (k < cps.size() && is_ascii_digit(cps[k])) {
                        num.push_back(static_cast<char>(cps[k]));
                        ++k;
                    }
                    j = k;
                }
            }
            const std::string k = number_to_kanji(num);
            for (uint32_t cp : utf8_decode(k)) after_numbers.push_back(cp);
            i = j;
            continue;
        }
        after_numbers.push_back(cps[i]);
        ++i;
    }

    // Tilde variants become the long vowel mark.
    std::vector<uint32_t> mapped;
    for (size_t i = 0; i < after_numbers.size(); ++i) {
        uint32_t cp = after_numbers[i];
        if (cp == '~' || cp == 0xFF5E || cp == 0x301C) {
            mapped.push_back(0x30FC);
            continue;
        }
        // "・・・" / "···" -> "..."
        if ((cp == 0x30FB || cp == 0x00B7) && i + 2 < after_numbers.size() &&
            after_numbers[i + 1] == cp && after_numbers[i + 2] == cp) {
            mapped.push_back('.');
            mapped.push_back('.');
            mapped.push_back('.');
            i += 2;
            continue;
        }
        std::string replacement;
        if (map_single_punctuation(cp, replacement)) {
            for (uint32_t r : utf8_decode(replacement)) mapped.push_back(r);
            continue;
        }
        mapped.push_back(cp);
    }

    // Keep only characters the OpenJTalk frontend can read.
    std::vector<uint32_t> filtered;
    for (uint32_t cp : mapped) {
        if (cp == 0x3099 || cp == 0x309A) continue;  // combining dakuten/handakuten
        if (is_allowed_char(cp)) filtered.push_back(cp);
    }
    return join_codepoints(filtered);
}

std::string replace_japanese_punctuation(const std::string& text) {
    std::vector<uint32_t> cps = utf8_decode(text);
    std::vector<uint32_t> out;
    for (size_t i = 0; i < cps.size(); ++i) {
        uint32_t cp = cps[i];
        if (cp == 0x2026) {
            out.push_back('.');
            out.push_back('.');
            out.push_back('.');
            continue;
        }
        if ((cp == 0x30FB || cp == 0x00B7) && i + 2 < cps.size() &&
            cps[i + 1] == cp && cps[i + 2] == cp) {
            out.push_back('.');
            out.push_back('.');
            out.push_back('.');
            i += 2;
            continue;
        }
        std::string replacement;
        if (map_single_punctuation(cp, replacement)) {
            for (uint32_t r : utf8_decode(replacement)) out.push_back(r);
            continue;
        }
        if (is_allowed_char(cp)) out.push_back(cp);
    }
    return join_codepoints(out);
}

}  // namespace sbv2
