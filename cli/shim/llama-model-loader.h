/* Stand-in for llama.cpp's model loader: metadata lookups only. Reader in he_vocab.cpp. */
#pragma once
#include "llama-impl.h"
#include "gguf.h"
#include <cstdint>
#include <type_traits>
bool he_kv_str(const gguf_context * c, const char * key, std::string & out);
bool he_kv_int(const gguf_context * c, const char * key, bool want_bool, int64_t & out);
struct llama_model_loader {
    gguf_context * metadata = nullptr;
    LLM_KV kv;
    template <typename T> bool get_key(llm_kv k, T & out, bool required = true) {
        const std::string key = kv(k); bool ok;
        if constexpr (std::is_same_v<T, std::string>) ok = he_kv_str(metadata, key.c_str(), out);
        else { static_assert(std::is_integral_v<T>); int64_t v = 0; ok = he_kv_int(metadata, key.c_str(), std::is_same_v<T, bool>, v);
            if (ok) { if (!std::is_same_v<T, bool> && (int64_t)(T)v != v) throw std::runtime_error("value out of range for " + key); out = (T)v; } }
        if (!ok && required) throw std::runtime_error("key not found in model: " + key);
        return ok;
    }
};
