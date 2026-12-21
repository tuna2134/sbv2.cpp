#include "gguf_model.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>

#include "ggml-alloc.h"

namespace sbv2 {

GgufModel::~GgufModel() {
    reset();
}

void GgufModel::reset() {
    if (buf_) {
        ggml_backend_buffer_free(buf_);
        buf_ = nullptr;
    }
    if (ctx_) {
        ggml_free(ctx_);
        ctx_ = nullptr;
    }
    if (gguf_) {
        gguf_free(gguf_);
        gguf_ = nullptr;
    }
}

void GgufModel::load(const std::string& path) {
    reset();
    path_ = path;
    gguf_init_params params{};
    // Mirror llama.cpp's model loader: create tensor metadata first, allocate
    // one CPU backend buffer for the weights, then stream the tensor data in
    // from the GGUF file.  This gives every weight tensor a real buffer, which
    // lets ggml_backend_sched treat them as pre-allocated graph leaves.
    params.no_alloc = true;
    params.ctx = &ctx_;
    gguf_ = gguf_init_from_file(path.c_str(), params);
    if (!gguf_ || !ctx_) {
        reset();
        throw std::runtime_error("failed to load GGUF file: " + path);
    }
    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_cpu_buffer_type());
    if (!buf_) {
        reset();
        throw std::runtime_error("failed to allocate CPU backend buffer for GGUF weights: " + path);
    }
    ggml_backend_buffer_set_usage(buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        reset();
        throw std::runtime_error("failed to reopen GGUF file: " + path);
    }
    const size_t data_offset = gguf_get_data_offset(gguf_);
    std::vector<uint8_t> chunk(4 * 1024 * 1024);
    for (ggml_tensor* t = ggml_get_first_tensor(ctx_); t != nullptr;
         t = ggml_get_next_tensor(ctx_, t)) {
        const int64_t id = gguf_find_tensor(gguf_, t->name);
        if (id < 0) {
            reset();
            throw std::runtime_error(std::string("GGUF tensor info missing for: ") + t->name);
        }
        const size_t nbytes = ggml_nbytes(t);
        size_t offset = 0;
        file.seekg(static_cast<std::streamoff>(data_offset + gguf_get_tensor_offset(gguf_, id)),
                   std::ios::beg);
        if (!file) {
            reset();
            throw std::runtime_error(std::string("failed to seek GGUF tensor: ") + t->name);
        }
        while (offset < nbytes) {
            const size_t n = std::min(chunk.size(), nbytes - offset);
            file.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(n));
            if (!file) {
                reset();
                throw std::runtime_error(std::string("failed to read GGUF tensor: ") + t->name);
            }
            ggml_backend_tensor_set(t, chunk.data(), offset, n);
            offset += n;
        }
    }
}

void GgufModel::load_from_buffer(const void* data, size_t size) {
    reset();
    if (!data || size == 0) {
        throw std::runtime_error("cannot load GGUF from an empty buffer");
    }
    path_.clear();
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = &ctx_;
    gguf_ = gguf_init_from_buffer(data, size, params);
    if (!gguf_ || !ctx_) {
        reset();
        throw std::runtime_error("failed to parse GGUF buffer");
    }
    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_cpu_buffer_type());
    if (!buf_) {
        reset();
        throw std::runtime_error("failed to allocate CPU backend buffer for GGUF weights");
    }
    ggml_backend_buffer_set_usage(buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const uint8_t* base = static_cast<const uint8_t*>(data);
    const size_t data_offset = gguf_get_data_offset(gguf_);
    for (ggml_tensor* t = ggml_get_first_tensor(ctx_); t != nullptr;
         t = ggml_get_next_tensor(ctx_, t)) {
        const int64_t id = gguf_find_tensor(gguf_, t->name);
        if (id < 0) {
            reset();
            throw std::runtime_error(std::string("GGUF tensor info missing for: ") + t->name);
        }
        const size_t offset = data_offset + gguf_get_tensor_offset(gguf_, id);
        const size_t nbytes = ggml_nbytes(t);
        if (offset > size || nbytes > size - offset) {
            reset();
            throw std::runtime_error(std::string("GGUF tensor data is out of bounds: ") + t->name);
        }
        ggml_backend_tensor_set(t, base + offset, 0, nbytes);
    }
}

bool GgufModel::has(const std::string& key) const {
    return gguf_ && gguf_find_key(gguf_, key.c_str()) >= 0;
}

uint32_t GgufModel::get_u32(const std::string& key, uint32_t def) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) {
        return def;
    }
    const auto type = gguf_get_kv_type(gguf_, id);
    if (type == GGUF_TYPE_UINT32) return gguf_get_val_u32(gguf_, id);
    if (type == GGUF_TYPE_INT32) return static_cast<uint32_t>(gguf_get_val_i32(gguf_, id));
    if (type == GGUF_TYPE_UINT64) return static_cast<uint32_t>(gguf_get_val_u64(gguf_, id));
    if (type == GGUF_TYPE_INT64) return static_cast<uint32_t>(gguf_get_val_i64(gguf_, id));
    if (type == GGUF_TYPE_BOOL) return gguf_get_val_bool(gguf_, id) ? 1u : 0u;
    throw std::runtime_error("GGUF key is not an integer: " + key);
}

int32_t GgufModel::get_i32(const std::string& key, int32_t def) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) {
        return def;
    }
    const auto type = gguf_get_kv_type(gguf_, id);
    if (type == GGUF_TYPE_INT32) return gguf_get_val_i32(gguf_, id);
    if (type == GGUF_TYPE_UINT32) return static_cast<int32_t>(gguf_get_val_u32(gguf_, id));
    if (type == GGUF_TYPE_INT64) return static_cast<int32_t>(gguf_get_val_i64(gguf_, id));
    if (type == GGUF_TYPE_UINT64) return static_cast<int32_t>(gguf_get_val_u64(gguf_, id));
    if (type == GGUF_TYPE_BOOL) return gguf_get_val_bool(gguf_, id) ? 1 : 0;
    throw std::runtime_error("GGUF key is not an integer: " + key);
}

float GgufModel::get_f32(const std::string& key, float def) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) {
        return def;
    }
    const auto type = gguf_get_kv_type(gguf_, id);
    if (type == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(gguf_, id);
    if (type == GGUF_TYPE_FLOAT64) return static_cast<float>(gguf_get_val_f64(gguf_, id));
    throw std::runtime_error("GGUF key is not a float: " + key);
}

bool GgufModel::get_bool(const std::string& key, bool def) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) {
        return def;
    }
    if (gguf_get_kv_type(gguf_, id) == GGUF_TYPE_BOOL) {
        return gguf_get_val_bool(gguf_, id);
    }
    return get_u32(key, def ? 1 : 0) != 0;
}

std::string GgufModel::get_str(const std::string& key, const std::string& def) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) {
        return def;
    }
    if (gguf_get_kv_type(gguf_, id) != GGUF_TYPE_STRING) {
        throw std::runtime_error("GGUF key is not a string: " + key);
    }
    return gguf_get_val_str(gguf_, id);
}

std::vector<int32_t> GgufModel::get_i32_array(const std::string& key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) {
        return {};
    }
    const auto type = gguf_get_kv_type(gguf_, id);
    if (type != GGUF_TYPE_ARRAY) {
        throw std::runtime_error("GGUF key is not an array: " + key);
    }
    const auto elem_type = gguf_get_arr_type(gguf_, id);
    const size_t n = gguf_get_arr_n(gguf_, id);
    std::vector<int32_t> out(n);
    const void* data = gguf_get_arr_data(gguf_, id);
    if (elem_type == GGUF_TYPE_INT32) {
        std::memcpy(out.data(), data, n * sizeof(int32_t));
    } else if (elem_type == GGUF_TYPE_UINT32) {
        const auto* p = static_cast<const uint32_t*>(data);
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(p[i]);
    } else if (elem_type == GGUF_TYPE_INT64) {
        const auto* p = static_cast<const int64_t*>(data);
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(p[i]);
    } else if (elem_type == GGUF_TYPE_UINT64) {
        const auto* p = static_cast<const uint64_t*>(data);
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(p[i]);
    } else {
        throw std::runtime_error("unsupported GGUF integer array type: " + key);
    }
    return out;
}

std::vector<std::string> GgufModel::get_str_array(const std::string& key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) {
        return {};
    }
    if (gguf_get_kv_type(gguf_, id) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(gguf_, id) != GGUF_TYPE_STRING) {
        throw std::runtime_error("GGUF key is not a string array: " + key);
    }
    const size_t n = gguf_get_arr_n(gguf_, id);
    std::vector<std::string> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        out.emplace_back(gguf_get_arr_str(gguf_, id, i));
    }
    return out;
}

ggml_tensor* GgufModel::tensor(const std::string& name) const {
    ggml_tensor* t = ggml_get_tensor(ctx_, name.c_str());
    if (!t) {
        throw std::runtime_error("GGUF tensor not found: " + name);
    }
    return t;
}

ggml_tensor* GgufModel::tensor_opt(const std::string& name) const {
    return ggml_get_tensor(ctx_, name.c_str());
}

}  // namespace sbv2
