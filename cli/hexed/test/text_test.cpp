// text_test.cpp: one value is changed in random JSON texts with remarks, blanks and commas left over. What is read afterwards has to be exactly what was meant, and
// every remark and every other sign has to be there still. Built with sandbox.o. -DFAULT=1: a remark is taken for text; =2: the comma is forgotten: both must FAIL.
#include "../settings.cpp"
#include <random>
using namespace hexed;
static std::mt19937 g(7); static int pick(int n) { return (int) (g() % (unsigned) n); }
static int marks = 0;
static std::string gap() { std::string s; for (int i = pick(3); i--;) switch (pick(5)) { case 0: s += "\n  "; break; case 1: s += " // r" + std::to_string(marks++) + " \", } { : /*\n"; break; case 2: s += "/* r" + std::to_string(marks++) + " \" , ] // */"; break; default: s += " "; } return s; }
static const char * const names[] = { "args", "here", "everywhere", "temp", "a\"b", "//x", "port", "{", "\\" };
static std::string any(int deep, bool object) {
    if (!object && (deep > 3 || pick(3))) { static const char * const v[] = { "1", "-2.5e3", "true", "null", "\"t\"", "\"a // b\"", "\"/* \\\" }\"", "[ 1, /* r */ 2 ]", "[]", "\"\\\\\"" }; return v[pick(10)]; }
    std::string s = "{" + gap(); int n = pick(5); std::vector<int> of(9); for (int i = 0; i < 9; i++) of[(size_t) i] = i; std::shuffle(of.begin(), of.end(), g);
    for (int i = 0; i < n; i++) s += json(names[of[(size_t) i]]).dump() + gap() + ":" + gap() + any(deep + 1, false) + gap() + (i + 1 < n || !pick(3) ? "," : "") + gap();
    return s + "}";
}
int main() {
    int bad = 0, made = 0;
    for (int i = 0; i < 60000; i++) {
        marks = 0; std::string t = gap() + any(0, true) + gap(), plain = t; drop_last_commas(plain); json top = json::parse(plain, nullptr, false, true); if (top.is_discarded()) { printf("FAIL not a text of its own: %s\n", t.c_str()); return 1; }
        std::vector<std::string> at; json * x = &top; for (int k = 1 + pick(3); k--;) { std::string n = names[pick(9)]; if (!x->is_object()) break; if (x->contains(n) && !(*x)[n].is_object() && k) k = 0; at.push_back(n); if (!x->contains(n)) (*x)[n] = k ? json::object() : json(nullptr); x = &(*x)[n]; }
        const bool replaced = !x->is_null(); static const json v[] = { 8192, 0.5, "x // \"y\" }", true, "" }; *x = v[pick(5)]; made++;
#if FAULT == 1
        std::string u = t; { size_t c = u.find("//"); if (c != std::string::npos) u.replace(c, 2, "\"\""); }
#elif FAULT == 2
        std::string u = with_value(t, at, *x); if (size_t c = u.find(','); c != std::string::npos) u.erase(c, 1);
#else
        const std::string u = with_value(t, at, *x);
#endif
        std::string p = u; drop_last_commas(p); const json got = json::parse(p, nullptr, false, true); int left = 0; for (int m = 0; m < marks; m++) left += u.find("r" + std::to_string(m) + " \"") != std::string::npos;
        if (got.is_discarded() || got != top || (left != marks && !replaced)) { if (++bad < 4) printf("FAIL %s\n--- became\n%s\n--- meant %s\n", t.c_str(), u.c_str(), top.dump().c_str()); }
    }
    printf(bad ? "FAIL %d of %d texts\n" : "text: %d of %d texts as meant\n", bad ? bad : made, made); return bad != 0;
}
