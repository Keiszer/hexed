/* llama.cpp's own chat formatting and tokenizer, for comparison: MODEL CASES. Each case line: template file or -, effort or -, system or -, user (C escapes). Prints ids. */
#include "chat.h"
#include "llama.h"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
static std::string un(const std::string & s) { std::string o; for (size_t i = 0; i < s.size(); i++) if (s[i] == '\\' && i + 1 < s.size()) { i++; o += s[i] == 'n' ? '\n' : s[i] == 't' ? '\t' : s[i]; } else o += s[i]; return o; }
int main(int, char ** a) {
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr); llama_backend_init(); auto mp = llama_model_default_params(); mp.vocab_only = true; const char * two[2] = { a[1], getenv("TABLE") }; llama_model * m = llama_model_load_from_splits(two, 2, mp); if (!m) return 1; const llama_vocab * v = llama_model_get_vocab(m);
    std::ifstream f(a[2]); std::string l;
    while (std::getline(f, l)) { std::vector<std::string> c; std::stringstream ss(l); std::string x; while (std::getline(ss, x, '\t')) c.push_back(x);
        std::string t; if (c[0] != "-") { std::ifstream g(c[0]); std::stringstream q; q << g.rdbuf(); t = q.str(); }
        auto tm = common_chat_templates_init(m, t); common_chat_templates_inputs in; in.use_jinja = true; in.add_generation_prompt = true; in.enable_thinking = c[1] != "off"; if (c[1] != "-") in.chat_template_kwargs["reasoning_effort"] = "\"" + c[1] + "\"";
        if (c[2] != "-") { common_chat_msg s; s.role = "system"; s.content = un(c[2]); in.messages.push_back(s); } common_chat_msg u; u.role = "user"; u.content = un(c[3]); in.messages.push_back(u);
        const auto p = common_chat_templates_apply(tm.get(), in); std::string flat; for (const auto & q : p.prompt.parts) flat += q.text;
        std::vector<llama_token> ids(flat.size() + 16); const int n = llama_tokenize(v, flat.c_str(), (int) flat.size(), ids.data(), (int) ids.size(), false, true); for (int i = 0; i < n; i++) printf("%s%d", i ? "," : "", ids[i]); puts(""); }
}
