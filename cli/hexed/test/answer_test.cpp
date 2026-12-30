// answer_test MODEL: answers cut into tokens in every way the vocabulary allows give the same reasoning, text and calls.
#include "../answer.h"
#include "../../quasar/he_chat.h"
#include <cstdio>
#include <random>
using namespace hexed;
int main(int c, char ** a) {
    char err[500]; he_vocab * v = c == 2 ? he_vocab_open(a[1], err, sizeof err) : nullptr; if (!v) { puts("no model"); return 2; }
    int bad = 0, done = 0; std::mt19937 g(1); const Markers m(v);
    const auto encode = [&](const std::string & s, bool special) { std::vector<uint32_t> t(s.size() + 8); t.resize((size_t) he_vocab_encode(v, s.data(), s.size(), special ? 3 : 2, t.data(), (int32_t) t.size())); return t; };
    int64_t byte[256]; std::fill(byte, byte + 256, -1); for (int32_t i = he_vocab_size(v); i-- > 0;) { char b[256]; if (he_vocab_piece(v, (uint32_t) i, 0, b, sizeof b) == 1) byte[(unsigned char) b[0]] = i; }
    // whole: as the model would write it. odd: cut at random places, also inside characters
    const auto tokens = [&](const std::string & s, bool odd) { std::vector<uint32_t> t; for (size_t i = 0, n; i < s.size(); i += n) { uint32_t id; n = he_vocab_marker_at(v, s.data() + i, s.size() - i, &id); if (n) { t.push_back(id); continue; } size_t e = i; while (e < s.size() && !he_vocab_marker_at(v, s.data() + e, s.size() - e, &id)) e++; if (odd && g() % 3) { t.push_back((uint32_t) byte[(unsigned char) s[i]]); n = 1; continue; } n = e - i; if (odd) { n = std::min<size_t>(n, 1 + g() % 9); while (i + n < e && ((unsigned char) s[i + n] & 0xC0) == 0x80) n++; if (((unsigned char) s[i] & 0xC0) == 0x80) { t.push_back((uint32_t) byte[(unsigned char) s[i]]); n = 1; continue; } } const auto x = encode(s.substr(i, n), false); t.insert(t.end(), x.begin(), x.end()); } return t; };
    const json tools = json::parse(R"([{"type":"function","function":{"name":"run","parameters":{"type":"object","properties":{"cmd":{"type":"string"},"n":{"type":"integer"},"deep":{"type":"object"},"on":{"type":"boolean"},"x":{"anyOf":[{"type":"number"},{"type":"null"}]},"l":{"type":["array","null"]}}}}}])");
    struct Want { std::string reasoning, text, calls; bool stopped = false; };
    const auto test = [&](const char * name, const std::string & prompt, const std::string & answer, const Want & w, const json & t, std::vector<std::string> stop = {}) {
        for (int r = 0; r < 12; r++) { Answer x(v, m, t, stop, tokens(prompt, false)); std::string re, te, ca; const auto add = [&](const Delta & d) { re += d.reasoning; te += d.text; for (const auto & k : d.calls) ca += k.name + k.arguments + ";"; for (const std::string & s : { d.reasoning, d.text }) (void) json(s).dump(); };
            for (uint32_t id : tokens(answer, r > 0)) add(x.take(id));
            add(x.finish()); done++;
            if (re != w.reasoning || te != w.text || ca != w.calls || x.stopped() != w.stopped || x.called() != !w.calls.empty()) { if (bad++ < 12) printf("FAIL %s (cut %d)\n  reasoning %s\n  text %s\n  calls %s stopped %d\n", name, r, json(re).dump(-1, ' ', false, json::error_handler_t::replace).c_str(), json(te).dump(-1, ' ', false, json::error_handler_t::replace).c_str(), ca.c_str(), x.stopped()); } } };
    // the forms of other vocabularies; which of them apply, the markers say
    const std::string both = "run{\"cmd\":\"it's, x=1\",\"n\":12};"; const json none = json::array();
    if (m.named) { const std::string A = "<|channel>thought\n", Z = "<channel|>", K = "<|tool_call>call:run{cmd:<|\"|>it's, x=1<|\"|>,n:12}<tool_call|>";
        test("named reasoning", "a", A + "hm\n" + Z + "Yes", { "hm", "Yes", "" }, none); test("named reasoning, begun by the prompt", "a" + A, "hm\n" + Z + "Yes", { "hm", "Yes", "" }, none); test("named reasoning, its name still to come", "a<|channel>", "thought\nhm" + Z + "Yes", { "hm", "Yes", "" }, none);
        test("no reasoning", "a" + A + Z, "thought\nYes", { "", "thought\nYes", "" }, none); test("only the name", "a", "<|channel>thought", { "", "", "" }, none);
        test("call:", "a", A + "hm\n" + Z + "Look.\n" + K + K, { "hm", "Look.", both + both }, tools); test("call: without tools", "a", K, { "", K, "" }, none); test("call: cut off", "a", K.substr(0, 40), { "", K.substr(0, 40), "" }, tools);
        test("call: nested", "a", "<|tool_call>call:run{deep:{a:[1,<|\"|>}<|\"|>],<|\"|>b c<|\"|>:null},on:true}<tool_call|>", { "", "", "run{\"deep\":{\"a\":[1,\"}\"],\"b c\":null},\"on\":true};" }, tools); test("call: nothing given", "a", "<|tool_call>call:run{}<tool_call|>", { "", "", "run{};" }, tools);
        for (const char * x : { "call:run{cmd:", "call:{}", "run", "call:run{} more" }) test("no call", "a", std::string("<|tool_call>") + x + "<tool_call|>", { "", std::string("<|tool_call>") + x + "<tool_call|>", "" }, tools); }
    if (m.call_text == "<|tool_call_start|>") { const std::string A = "<|tool_call_start|>", Z = "<|tool_call_end|>";
        test("[f()]", "a", "<think>hm</think>Look. " + A + "[run(cmd='it's, x=1', n=12), run(cmd=\"it's, x=1\", n=12)]" + Z + "after", { "hm", "Look.after", both + both }, tools); test("[f()] nothing given", "a", A + "[run()]" + Z, { "", "", "run{};" }, tools);
        test("[f()] all kinds", "a", A + "[run(deep={\"a\": [1, 'b']}, on=True, x=None, n=-1.5e3, cmd=\"a\\n\\\"b\\\" \\d \\u00e9\")]" + Z, { "", "", "run{\"deep\":{\"a\":[1,\"b\"]},\"on\":true,\"x\":null,\"n\":-1500.0,\"cmd\":\"a\\n\\\"b\\\" \\\\d é\"};" }, tools);
        for (const char * x : { "[run(cmd='a']", "[run(]", "run", "[run(1)]", "[]" }) test("no call", "a", A + x + Z, { "", A + x + Z, "" }, tools); }
    if (m.call_text == "[TOOL_CALLS]") { const std::string T = "[THINK]", E = "[/THINK]", C = "[TOOL_CALLS]", K = C + "run[ARGS]{\"cmd\": \"it's, x=1\", \"n\": 12}"; // no end mark: the next call or the end of the answer ends one
        test("[THINK]", "a[/INST]", T + "hm\n" + E + "\nYes", { "hm", "Yes", "" }, none); test("[THINK], begun by the prompt", "a" + T, "hm" + E + "Yes", { "hm", "Yes", "" }, none); test("[ARGS]", "a", T + "hm" + E + "Look.\n" + K, { "hm", "Look.", both }, tools);
        test("[ARGS] twice", "a", K + K, { "", "", both + both }, tools); test("[ARGS] with [CALL_ID]", "a", C + "run[CALL_ID]a1b2c3d4e[ARGS]{\"cmd\": \"it's, x=1\", \"n\": 12}", { "", "", both }, tools); test("[ARGS] nothing given", "a", C + "run[ARGS]{}", { "", "", "run{};" }, tools);
        test("[ARGS] nested, blanks around", "a", C + "run[ARGS] {\"deep\": {\"a\": [1, \"}[ARGS\"]}, \"on\": true}\n", { "", "", "run{\"deep\":{\"a\":[1,\"}[ARGS\"]},\"on\":true};" }, tools); test("one that is none, then a call", "a", C + "run" + K, { "", C + "run", both }, tools);
        test("without tools", "a", C + "run", { "", C + "run", "" }, none); for (const char * x : { "run[ARGS]{\"cmd\": \"a", "run[ARGS][1]", "[ARGS]{}", "run it[ARGS]{}", "run" }) test("no call", "a", C + x, { "", C + x, "" }, tools); }
    if (m.start >= 0) { const std::string S = "<|start|>assistant", G = "<|message|>", Z = "<|eom|>", K = " to=run" + G + "<atem:function_calls>\n<atem:invoke name=\"run\">\n<atem:parameter name=\"cmd\">it's, x=1</atem:parameter>\n<atem:parameter name=\"n\">12</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        test("to the user", "a" + S, " to=user" + G + "Yes\n\nno", { "", "Yes\n\nno", "" }, none); test("no recipient", "a" + S, G + "Yes", { "", "Yes", "" }, none); test("reasoning, then text", "a" + S, " to=self" + G + "hm" + Z + S + " to=user" + G + "Yes", { "hm", "Yes", "" }, none);
        test("two messages of calls", "a" + S, " to=self" + G + "hm" + Z + S + " to=commentary" + G + "Look." + Z + S + K + Z + S + K, { "hm", "Look.", both + both }, tools); test("two texts", "a" + S, " to=commentary" + G + "One" + Z + S + " to=user" + G + "Two", { "", "One\n\nTwo", "" }, none);
        test("call cut off", "a" + S, " to=run" + G + "<atem:function_calls>\n<atem:inv", { "", "<atem:function_calls>\n<atem:inv", "" }, tools); test("only a header", "a" + S, " to=us", { "", "", "" }, none); }
    if (m.call < 0 && m.start < 0) {
        test("bare call", "a", "{\"name\": \"run\", \"parameters\": {\"cmd\": \"it's, x=1\", \"n\": 12}}", { "", "", both }, tools); test("JSON as text", "a", "{\"name\": \"walk\", \"parameters\": {}}", { "", "{\"name\": \"walk\", \"parameters\": {}}", "" }, tools);
        test("JSON without tools", "a", "{\"name\": \"run\", \"parameters\": {}}", { "", "{\"name\": \"run\", \"parameters\": {}}", "" }, none); test("text first", "a", "Look: {\"name\": \"run\", \"parameters\": {}}", { "", "Look: {\"name\": \"run\", \"parameters\": {}}", "" }, tools); test("a brace", "a", "{ x }", { "", "{ x }", "" }, tools); }
    if (m.think >= 0 && !m.named && m.call_text == "<tool_call>") {
    const std::string T = "<think>", E = "</think>", C = "<tool_call>", D = "</tool_call>"; const json no = json::array();
    test("text", "hi", "Hello 日本語 🙂 there.", { "", "Hello 日本語 🙂 there.", "" }, no); test("reasoning begun by the prompt", "a" + T, "\nhm, 🙂\n" + E + "\n\nYes\n", { "hm, 🙂", "Yes", "" }, no);
    test("reasoning begun with a blank line", "a" + T + "\n", "hm" + E + "Yes", { "hm", "Yes", "" }, no); test("reasoning switched off", "a" + T + E, "Yes\n\nno", { "", "Yes\n\nno", "" }, no); test("Qwen3 without reasoning", "a" + T + "\n\n" + E + "\n\n", "Yes", { "", "Yes", "" }, no);
    test("reasoning begun by the model", "a", T + "\nhm\n" + E + "\n\nYes", { "hm", "Yes", "" }, no); test("only reasoning, cut off", "a" + T, "hm, so", { "hm, so", "", "" }, no);
    const std::string call = C + "\n<function=run>\n<parameter=cmd>\nls -l\necho \"x < y\"\n</parameter>\n<parameter=n>\n12\n</parameter>\n</function>\n" + D, made = "run{\"cmd\":\"ls -l\\necho \\\"x < y\\\"\",\"n\":12};";
    test("call", "a" + T, "I look" + E + "\n\nLet me see.\n\n" + call, { "I look", "Let me see.", made }, tools); test("two calls", "a", call + "\n" + call, { "", "", made + made }, tools); test("call without tools stays text", "a", call, { "", call, "" }, no);
    test("call in Qwen3's form", "a", C + "\n{\"name\": \"run\", \"arguments\": {\"cmd\": \"é\", \"n\": 1.5}}\n" + D, { "", "", "run{\"cmd\":\"é\",\"n\":1.5};" }, tools);
    test("types", "a", C + "<function=run><parameter=cmd>12</parameter><parameter=deep>{\"a\": [1, null]}</parameter><parameter=on>True</parameter><parameter=x>null</parameter><parameter=l>[1]</parameter><parameter=other>7</parameter></function>" + D, { "", "", "run{\"cmd\":\"12\",\"deep\":{\"a\":[1,null]},\"on\":true,\"x\":null,\"l\":[1],\"other\":\"7\"};" }, tools);
    test("no arguments", "a", C + "\n<function=run>\n</function>\n" + D, { "", "", "run{};" }, tools); test("markup inside a value", "a", C + "\n<function=run>\n<parameter=cmd>\na</parameter> b </function>\n</parameter>\n</function>\n" + D, { "", "", "run{\"cmd\":\"a</parameter> b </function>\"};" }, tools);
    for (const std::string & x : std::vector<std::string>{ "\n<function=run>\n<parameter=cmd>\nls\n</function>\n", "{\"name\": \"run\", \"arguments\": ", "{\"name\": 5}", "nonsense", "", "<function=>\n</function>", "<function=run><parameter=a>1</parameter><parameter=a>2</parameter></function>", "{\"name\":\"run\",\"arguments\":[1]}" }) test("broken call stays text", "a", "See " + C + x + D + " ok", { "", "See " + C + x + D + " ok", "" }, tools);
    test("call cut off", "a", "x\n" + C + "\n<function=run>\n<param", { "", "x\n" + C + "\n<function=run>\n<param", "" }, tools);
    test("stop", "a" + T, "one STOP" + E + "two STOP three", { "one STOP", "two ", "", true }, no, { "STOP" }); test("stop at the front", "a", "\n\nSTOP", { "", "", "", true }, no, { "STOP" }); test("beginning of a stop text", "a", "xST", { "", "xST", "" }, no, { "STOP", "STX" }); test("earliest stop text", "a", "a--b##c", { "", "a", "", true }, no, { "##", "--" }); test("stop before a call", "a", "END" + call, { "", "", "", true }, tools, { "END" });
    }
    // bytes that are no characters, and arguments nested without end
    Answer x(v, {}); std::string all; for (int i = 0; i < 20000; i++) { const auto d = x.take((uint32_t) (g() % (uint32_t) he_vocab_size(v))); all += d.text; (void) json(d.text).dump(); } all += x.finish().text; done++; if (all.size() < 20000) { bad++; puts("FAIL random tokens"); }
    ToolCall o; done++; if (parse_tool_call("{\"name\":\"run\",\"arguments\":" + std::string(100000, '['), tools, o)) { bad++; puts("FAIL deep arguments"); }
    printf("%d of %d checks pass\n", done - bad, done); he_vocab_close(v); return bad != 0;
}
