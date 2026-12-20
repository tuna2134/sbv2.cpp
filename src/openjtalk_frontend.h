#pragma once

#include <memory>
#include <string>
#include <vector>

namespace sbv2 {

struct JTalkNode {
    std::string surface;
    std::string pron;
    std::string pos;
    int acc = 0;
    int mora_size = 0;
    int chain_flag = 0;
};

struct FrontendOutput {
    std::vector<JTalkNode> nodes;
    std::vector<std::string> labels;
};

// OpenJTalk's text frontend (MeCab -> NJD -> JPCommon labels), without the
// HTS speech synthesizer.  The instance is not thread-safe.
class OpenJTalkFrontend {
public:
    OpenJTalkFrontend();
    ~OpenJTalkFrontend();
    OpenJTalkFrontend(const OpenJTalkFrontend&) = delete;
    OpenJTalkFrontend& operator=(const OpenJTalkFrontend&) = delete;

    void load(const std::string& dict_dir);
    FrontendOutput run(const std::string& text);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sbv2
