#include "utf8_util.h"

#include <cstdlib>

#include "utf8proc.h"

namespace sbv2 {

std::vector<uint32_t> utf8_decode(const std::string& text) {
    std::vector<uint32_t> out;
    const auto* p = reinterpret_cast<const utf8proc_uint8_t*>(text.data());
    utf8proc_ssize_t remaining = static_cast<utf8proc_ssize_t>(text.size());
    while (remaining > 0) {
        utf8proc_int32_t cp = 0;
        const utf8proc_ssize_t n = utf8proc_iterate(p, remaining, &cp);
        if (n <= 0) {
            ++p;
            --remaining;
            continue;
        }
        out.push_back(static_cast<uint32_t>(cp));
        p += n;
        remaining -= n;
    }
    return out;
}

std::string utf8_encode(uint32_t cp) {
    utf8proc_uint8_t buf[4];
    const utf8proc_ssize_t n = utf8proc_encode_char(static_cast<utf8proc_int32_t>(cp), buf);
    if (n <= 0) return {};
    return std::string(reinterpret_cast<const char*>(buf), static_cast<size_t>(n));
}

std::string utf8_nfkc(const std::string& text) {
    utf8proc_uint8_t* out = nullptr;
    const utf8proc_ssize_t n = utf8proc_map(
        reinterpret_cast<const utf8proc_uint8_t*>(text.c_str()),
        0,
        &out,
        static_cast<utf8proc_option_t>(UTF8PROC_NULLTERM | UTF8PROC_STABLE |
                                       UTF8PROC_COMPOSE | UTF8PROC_COMPAT));
    if (n < 0 || !out) {
        if (out) std::free(out);
        return text;
    }
    std::string result(reinterpret_cast<const char*>(out), static_cast<size_t>(n));
    std::free(out);
    return result;
}

size_t utf8_length(const std::string& text) {
    return utf8_decode(text).size();
}

bool utf8_is_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') return true;
    if (cp == 0x00A0 || cp == 0x3000 || cp == 0x2028 || cp == 0x2029) return true;
    const utf8proc_property_t* prop = utf8proc_get_property(static_cast<utf8proc_int32_t>(cp));
    return prop && prop->category == UTF8PROC_CATEGORY_ZS;
}

bool utf8_is_punctuation(uint32_t cp) {
    const utf8proc_property_t* prop = utf8proc_get_property(static_cast<utf8proc_int32_t>(cp));
    if (!prop) return false;
    return prop->category == UTF8PROC_CATEGORY_PC || prop->category == UTF8PROC_CATEGORY_PD ||
           prop->category == UTF8PROC_CATEGORY_PS || prop->category == UTF8PROC_CATEGORY_PE ||
           prop->category == UTF8PROC_CATEGORY_PI || prop->category == UTF8PROC_CATEGORY_PF ||
           prop->category == UTF8PROC_CATEGORY_PO;
}

}  // namespace sbv2
