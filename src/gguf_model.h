#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

namespace sbv2 {

// Small RAII wrapper around a GGUF file.  Tensor metadata is created with
// no_alloc=true, then the weights are allocated in a CPU backend buffer and
// streamed in from the file.  This mirrors llama.cpp's model loader and lets
// ggml_backend_sched treat the weights as pre-allocated graph leaves.
class GgufModel {
public:
    GgufModel() = default;
    ~GgufModel();
    GgufModel(const GgufModel&) = delete;
    GgufModel& operator=(const GgufModel&) = delete;

    void load(const std::string& path);
    void load_from_buffer(const void* data, size_t size);

    bool has(const std::string& key) const;
    uint32_t get_u32(const std::string& key, uint32_t def = 0) const;
    int32_t get_i32(const std::string& key, int32_t def = 0) const;
    float get_f32(const std::string& key, float def = 0.0f) const;
    bool get_bool(const std::string& key, bool def = false) const;
    std::string get_str(const std::string& key, const std::string& def = "") const;
    std::vector<int32_t> get_i32_array(const std::string& key) const;
    std::vector<std::string> get_str_array(const std::string& key) const;

    ggml_tensor* tensor(const std::string& name) const;
    ggml_tensor* tensor_opt(const std::string& name) const;

    ggml_context* ctx() const { return ctx_; }
    const std::string& path() const { return path_; }

private:
    void reset();

    std::string path_;
    gguf_context* gguf_ = nullptr;
    ggml_context* ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
};

}  // namespace sbv2
