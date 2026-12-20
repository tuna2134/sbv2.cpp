#include "openjtalk_frontend.h"

#include <cstdio>
#include <stdexcept>

#include "jpcommon.h"
#include "mecab.h"
#include "njd.h"
#include "mecab2njd.h"
#include "njd2jpcommon.h"
#include "njd_set_accent_phrase.h"
#include "njd_set_accent_type.h"
#include "njd_set_digit.h"
#include "njd_set_long_vowel.h"
#include "njd_set_pronunciation.h"
#include "njd_set_unvoiced_vowel.h"
#include "text2mecab.h"

namespace sbv2 {

struct OpenJTalkFrontend::Impl {
    Mecab mecab{};
    NJD njd{};
    JPCommon jpcommon{};
    bool loaded = false;

    Impl() {
        Mecab_initialize(&mecab);
        NJD_initialize(&njd);
        JPCommon_initialize(&jpcommon);
    }

    ~Impl() {
        JPCommon_clear(&jpcommon);
        NJD_clear(&njd);
        Mecab_clear(&mecab);
    }
};

OpenJTalkFrontend::OpenJTalkFrontend() : impl_(new Impl()) {}

OpenJTalkFrontend::~OpenJTalkFrontend() = default;

void OpenJTalkFrontend::load(const std::string& dict_dir) {
    if (!Mecab_load(&impl_->mecab, dict_dir.c_str())) {
        throw std::runtime_error("failed to load OpenJTalk dictionary: " + dict_dir);
    }
    impl_->loaded = true;
}

FrontendOutput OpenJTalkFrontend::run(const std::string& text) {
    if (!impl_->loaded) {
        throw std::runtime_error("OpenJTalkFrontend::load() has not been called");
    }
    FrontendOutput result;
    if (text.empty()) {
        return result;
    }

    std::vector<char> mecab_text(text.size() * 4 + 1024);
    text2mecab(mecab_text.data(), text.c_str());
    Mecab_analysis(&impl_->mecab, mecab_text.data());
    mecab2njd(&impl_->njd, Mecab_get_feature(&impl_->mecab), Mecab_get_size(&impl_->mecab));
    njd_set_pronunciation(&impl_->njd);
    njd_set_digit(&impl_->njd);
    njd_set_accent_phrase(&impl_->njd);
    njd_set_accent_type(&impl_->njd);
    njd_set_unvoiced_vowel(&impl_->njd);
    njd_set_long_vowel(&impl_->njd);

    for (NJDNode* node = impl_->njd.head; node != nullptr; node = node->next) {
        JTalkNode n;
        n.surface = NJDNode_get_string(node);
        n.pron = NJDNode_get_pron(node);
        n.pos = NJDNode_get_pos(node);
        n.acc = NJDNode_get_acc(node);
        n.mora_size = NJDNode_get_mora_size(node);
        n.chain_flag = NJDNode_get_chain_flag(node);
        result.nodes.push_back(std::move(n));
    }

    njd2jpcommon(&impl_->jpcommon, &impl_->njd);
    JPCommon_make_label(&impl_->jpcommon);
    const int label_size = JPCommon_get_label_size(&impl_->jpcommon);
    char** labels = JPCommon_get_label_feature(&impl_->jpcommon);
    result.labels.reserve(static_cast<size_t>(label_size));
    for (int i = 0; i < label_size; ++i) {
        result.labels.emplace_back(labels[i]);
    }

    JPCommon_refresh(&impl_->jpcommon);
    NJD_refresh(&impl_->njd);
    Mecab_refresh(&impl_->mecab);
    return result;
}

}  // namespace sbv2
