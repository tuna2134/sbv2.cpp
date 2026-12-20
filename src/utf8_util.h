#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sbv2 {

std::vector<uint32_t> utf8_decode(const std::string& text);
std::string utf8_encode(uint32_t cp);
std::string utf8_nfkc(const std::string& text);
size_t utf8_length(const std::string& text);
bool utf8_is_space(uint32_t cp);
bool utf8_is_punctuation(uint32_t cp);

}  // namespace sbv2
