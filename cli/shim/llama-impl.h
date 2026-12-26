/* Stand-in for llama.cpp's llama-impl.h: only what llama-vocab.cpp uses. */
#pragma once
#include "ggml.h"
#include "llama-arch.h"
#include <string>
#include <vector>
#include <stdexcept>
void he_vocab_log(bool important, const char * fmt, ...) __attribute__((format(printf, 2, 3)));
std::string format(const char * fmt, ...) __attribute__((format(printf, 1, 2)));
#define LLAMA_LOG(...)       he_vocab_log(false, __VA_ARGS__)
#define LLAMA_LOG_INFO(...)  he_vocab_log(false, __VA_ARGS__)
#define LLAMA_LOG_DEBUG(...) he_vocab_log(false, __VA_ARGS__)
#define LLAMA_LOG_CONT(...)  he_vocab_log(false, __VA_ARGS__)
#define LLAMA_LOG_WARN(...)  he_vocab_log(false, __VA_ARGS__)
#define LLAMA_LOG_ERROR(...) he_vocab_log(true, __VA_ARGS__)
void replace_all(std::string & s, const std::string & search, const std::string & replace);
