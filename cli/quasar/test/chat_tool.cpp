// chat_tool MODEL: reads one request per line, {"template": or null, "messages":, "tools":, "vars":, "effort":}, and writes its token ids, or "! reason".
#include "he_chat.h"
#include "json.h"
#include <chrono>
#include <climits>
#include <iostream>
int main(int c, char ** v) {
    char err[2000]; he_vocab * voc = c == 2 ? he_vocab_open(v[1], err, sizeof err) : nullptr; if (!voc) { std::cerr << "no model\n"; return 2; }
    std::string line; std::vector<uint32_t> t(1 << 21);
    while (std::getline(std::cin, line)) {
        const common_json j = common_json::parse(line); std::string s[5]; const char * p[5] = {}; const char * const k[5] = { "template", "messages", "tools", "vars", "effort" };
        for (int i = 0; i < 5; i++) if (j.contains(k[i]) && !j.at(k[i]).is_null()) { s[i] = j.at(k[i]).is_string() ? j.at(k[i]).get<std::string>() : j.at(k[i]).dump(); p[i] = s[i].c_str(); }
        he_chat q = {}; q.tmpl = p[0] ? p[0] : he_vocab_chat_template(voc); q.messages = p[1]; q.vars = p[3]; q.effort = p[4];
#ifdef OLD
        std::string all; if (p[2]) { all = "{\"tools\":" + s[2] + "}"; q.vars = all.c_str(); }
#else
        q.tools = p[2];
#endif
        char * text = nullptr; const auto a = std::chrono::steady_clock::now(); const int32_t n = he_chat_encode(voc, &q, t.data(), (int32_t) t.size(), &text, err, sizeof err);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        if (n == INT32_MIN) { std::string e = err; for (char & x : e) if (x == '\n') x = ' '; std::cout << "! " << e << "\n"; }
        else if (getenv("TEXT")) std::cout << common_json(std::string(text)).dump() << "\n";
        else { for (int32_t i = 0; i < n; i++) std::cout << t[(size_t) i] << " "; std::cout << "\n"; }
        free(text);
        if (getenv("TIMES")) std::cerr << ms << " ms\n";
    }
    he_vocab_close(voc);
}
