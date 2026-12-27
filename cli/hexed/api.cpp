#include "api.h"
#include "../quasar/he_chat.h"
#include <algorithm>
#include <arpa/inet.h>
#include <climits>
#include <cmath>
#include <ctime>
#include <set>
#include <sys/prctl.h>
#include <sys/random.h>

namespace hexed {

using Clock = std::chrono::steady_clock;
static double a_second(double tokens, double ms) { return ms >= 1 ? tokens * 1000 / ms : 0; } // 0: too short to say
// reading and writing as the engine measured them, with the names llama.cpp's server uses
static json speeds(const hx_done & d) {
    const auto round = [](double x) { return std::round(x * 100) / 100; }; const uint32_t fresh = d.prompt > d.reused ? d.prompt - d.reused : 0;
    return { { "cache_n", d.reused }, { "prompt_n", fresh }, { "prompt_ms", round(d.read_ms) }, { "prompt_per_token_ms", fresh ? round(d.read_ms / fresh) : 0 }, { "prompt_per_second", round(a_second(fresh, d.read_ms)) },
             { "predicted_n", d.made }, { "predicted_ms", round(d.answer_ms) }, { "predicted_per_token_ms", d.made ? round(d.answer_ms / d.made) : 0 }, { "predicted_per_second", round(a_second(d.made, d.answer_ms)) } };
}
static std::string compact(const json & j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

bool same_key(const std::string & a, const std::string & b) {
    unsigned char d = a.size() != b.size();
    for (size_t i = 0; i < b.size(); i++) d |= (unsigned char) ((unsigned char) b[i] ^ (unsigned char) (a.empty() ? 0 : a[i % a.size()]));
    return d == 0 && !b.empty();
}

int json_depth(const std::string & s) {
    int depth = 0, most = 0; bool text = false;
    for (size_t i = 0; i < s.size(); i++) {
        const char c = s[i];
        if (text) { if (c == '\\') i++; else if (c == '"') text = false; }
        else if (c == '"') text = true;
        else if (c == '{' || c == '[') most = std::max(most, ++depth);
        else if (c == '}' || c == ']') depth--;
    }
    return most;
}

// One answer on its way to a client.
struct Api::Stream {
    std::mutex lock; Reply reply; Answer answer; bool live = false, usage = false, chat = true, over = false; std::string id, model; long long created = 0;
    Clock::time_point begun = Clock::now(), wrote = begun; std::string reasoning, text; json calls = json::array();
    Stream(Reply r, Answer a) : reply(std::move(r)), answer(std::move(a)) {}

    void event(const json & j) { reply->write("data: " + compact(j) + "\n\n"); wrote = Clock::now(); }
    void open() { if (!live || reply->begun()) return; reply->begin(200, "text/event-stream"); if (chat) event(chunk({ { "role", "assistant" }, { "content", "" } }, nullptr)); }
    json chunk(const json & delta, const json & why) const {
        if (!chat) return { { "id", id }, { "object", "text_completion" }, { "created", created }, { "model", model }, { "choices", json::array({ { { "index", 0 }, { "text", delta.value("content", "") }, { "finish_reason", why } } }) } };
        return { { "id", id }, { "object", "chat.completion.chunk" }, { "created", created }, { "model", model }, { "choices", json::array({ { { "index", 0 }, { "delta", delta }, { "finish_reason", why } } }) } };
    }
    void give(const Delta & d) {
        if (d.empty()) return;
        reasoning += d.reasoning; text += d.text; json list = json::array();
        for (const auto & c : d.calls) { json x = { { "id", c.id }, { "type", "function" }, { "function", { { "name", c.name }, { "arguments", c.arguments } } } }; calls.push_back(x); x["index"] = calls.size() - 1; list.push_back(x); }
        if (!live) return;
        open();
        if (!d.reasoning.empty()) event(chunk({ { "reasoning_content", d.reasoning } }, nullptr));
        if (!d.text.empty()) event(chunk({ { "content", d.text } }, nullptr));
        if (!list.empty()) event(chunk({ { "tool_calls", list } }, nullptr));
    }
};

Api::Api(Options o, const he_vocab * voc, Service & s, Log & l) : opt(std::move(o)), v(voc), marks(voc), service(s), log(l), born(time(nullptr)) {
    if (opt.chat_template.empty()) { const char * t = he_vocab_chat_template(v); if (!t) throw Refusal("this model has no chat template; give one with --chat-template-file"); opt.chat_template = t; }
    try { render(json::array({ { { "role", "user" }, { "content", "Hello" } } }), json::array(), opt.effort, json::object()); }
    catch (const Problem & p) { throw Refusal("the chat template does not work: " + printable(p.message, 600)); }
    worker = std::thread([this] { prepare(); });
}
Api::~Api() { { const std::lock_guard<std::mutex> hold(lock); ending = true; } changed.notify_all(); worker.join(); }

void Api::attach(HttpServer & h) {
    h.on_head = [this](const HttpRequest & r, const Reply & a) { return head(r, a); };
    h.on_request = [this](HttpRequest r, const Reply & a) { request(std::move(r), a); };
    h.on_tick = [this] { tick(); };
}

static void answer_error(const Reply & a, int status, const std::string & code, const std::string & message, const std::string & more = "") {
    a->send(status, "application/json", error_body(status == 401 ? "authentication_error" : status >= 500 ? "server_error" : status == 429 ? "rate_limit_error" : "invalid_request_error", code, message), more);
}

// Is this one of our own addresses? A page that points its name at this machine (DNS rebinding) sends its name, not an address.
static bool own_host(const std::string & h, int port, bool loopback) {
    std::string name = h, p;
    if (!h.empty() && h[0] == '[') { const size_t e = h.find(']'); if (e == std::string::npos) return false; name = h.substr(1, e - 1); if (e + 1 < h.size()) { if (h[e + 1] != ':') return false; p = h.substr(e + 2); } }
    else { const size_t c = h.find(':'); if (c != std::string::npos) { name = h.substr(0, c); p = h.substr(c + 1); } }
    if ((p.empty() ? "80" : p) != std::to_string(port)) return false;
    if (name == "localhost" || name == "127.0.0.1" || name == "::1") return true;
    unsigned char b[16]; return !loopback && (inet_pton(AF_INET, name.c_str(), b) == 1 || inet_pton(AF_INET6, name.c_str(), b) == 1);
}

bool Api::head(const HttpRequest & r, const Reply & a) {
    if (r.headers.count("origin")) { answer_error(a, 403, "origin_refused", "Requests from web pages are not accepted."); return false; }
    if ((opt.loopback || opt.key.empty()) && !own_host(r.header("host"), opt.port, opt.loopback)) { answer_error(a, 421, "wrong_host", "This server does not answer to that name."); return false; }
    if (r.path == "/health" || r.path == "/v1/health") {
        const auto s = service.state(); const bool ok = s == Service::READY;
        if (r.method != "GET") answer_error(a, 405, "method_not_allowed", "Use GET here.", "Allow: GET\r\n");
        else a->send(ok ? 200 : 503, "application/json", std::string("{\"status\":\"") + (ok ? "ok" : s == Service::LOADING ? "loading" : "error") + "\"}\n");
        return false;
    }
    if (!opt.key.empty()) {
        std::string k = r.header("authorization"); if (k.size() > 7 && !strcasecmp(k.substr(0, 7).c_str(), "bearer ")) k = k.substr(7); else k = r.header("x-api-key");
        if (!same_key(k, opt.key)) {
            wrong_keys++;
            if (Clock::now() - told_wrong_key > std::chrono::seconds(10)) { told_wrong_key = Clock::now(); log.line(r.client + " refused: " + (k.empty() ? "no key" : "wrong key") + " (" + std::to_string(wrong_keys) + " so far)"); }
            answer_error(a, 401, "invalid_api_key", "A valid API key is needed: Authorization: Bearer KEY.", "WWW-Authenticate: Bearer\r\n"); return false;
        }
    }
    const bool post = r.path == "/v1/chat/completions" || r.path == "/v1/completions", get = r.path == "/v1/models" || r.path.compare(0, 11, "/v1/models/") == 0 || r.path == "/v1/status" || r.path == "/metrics";
    if (!post && !get) { answer_error(a, 404, "not_found", "There is nothing at this address."); return false; }
    if (r.method != (post ? "POST" : "GET")) { answer_error(a, 405, "method_not_allowed", post ? "Use POST here." : "Use GET here.", post ? "Allow: POST\r\n" : "Allow: GET\r\n"); return false; }
    if (post) {
        std::string t = r.header("content-type"); t = t.substr(0, t.find(';')); while (!t.empty() && t.back() == ' ') t.pop_back();
        if (strcasecmp(t.c_str(), "application/json")) { answer_error(a, 415, "wrong_content_type", "Send Content-Type: application/json."); return false; }
        if (!r.headers.count("content-length")) { answer_error(a, 411, "length_required", "Send the request with a Content-Length."); return false; }
    }
    return true;
}

json Api::status() const {
    json j = service.status(); j["model"] = opt.model_id; j["power_mode"] = opt.power; return j;
}

void Api::request(HttpRequest r, const Reply & a) {
    if (r.method == "GET") {
        const json model = { { "id", opt.model_id }, { "object", "model" }, { "created", born }, { "owned_by", "hexed" }, { "context_window", opt.context }, { "max_tokens", opt.predict } };
        if (r.path == "/v1/models") a->send(200, "application/json", compact({ { "object", "list" }, { "data", json::array({ model }) } }) + "\n");
        else if (r.path == "/v1/status" || r.path == "/metrics") a->send(200, "application/json", compact(status()) + "\n");
        else if (r.path == "/v1/models/" + opt.model_id) a->send(200, "application/json", compact(model) + "\n");
        else answer_error(a, 404, "model_not_found", "This server has only one model; see /v1/models.");
        return;
    }
    { const std::lock_guard<std::mutex> hold(lock); work.push_back({ std::move(r), a }); }
    changed.notify_one();
}

void Api::tick() {
    std::vector<std::shared_ptr<Stream>> all;
    { const std::lock_guard<std::mutex> hold(lock); for (auto i = streams.begin(); i != streams.end();) { if (auto s = i->lock()) { all.push_back(s); ++i; } else i = streams.erase(i); } }
    for (const auto & s : all) { // tells clients that are waiting that the server is still there
        const std::lock_guard<std::mutex> hold(s->lock);
        if (!s->live || s->over || Clock::now() - s->wrote < std::chrono::seconds(5)) continue;
        s->open(); s->reply->write(": keepalive\n\n"); s->wrote = Clock::now();
    }
}

void Api::prepare() {
    prctl(PR_SET_NAME, "hexed-prepare");
    for (;;) {
        Work w;
        { std::unique_lock<std::mutex> hold(lock); changed.wait(hold, [&] { return ending || !work.empty(); }); if (ending) return; w = std::move(work.front()); work.pop_front(); }
        if (w.reply->closed()) continue;
        try { generate(w.request, w.reply, w.request.path == "/v1/chat/completions"); }
        catch (const Problem & p) { answer_error(w.reply, p.status, p.code, p.message, p.status == 429 || p.status == 503 ? "Retry-After: 5\r\n" : ""); }
        catch (const std::exception & e) { log.line(std::string("a request failed: ") + e.what()); answer_error(w.reply, 500, "internal_error", "The server could not handle this request."); }
    }
}

std::vector<uint32_t> Api::render(const json & messages, const json & tools, const std::string & effort, const json & vars) const {
    const std::string m = compact(messages), t = compact(tools); json all = opt.vars.empty() ? json::object() : json::parse(opt.vars); for (const auto & [k, x] : vars.items()) all[k] = x; const std::string w = compact(all);
    he_chat c = {}; c.tmpl = opt.chat_template.c_str(); c.messages = m.c_str(); c.effort = effort.empty() ? nullptr : effort.c_str(); c.vars = all.empty() ? nullptr : w.c_str(); c.tools = tools.empty() ? nullptr : t.c_str();
    std::vector<uint32_t> out(opt.context); char err[1500] = ""; const int32_t n = he_chat_encode(v, &c, out.data(), (int32_t) out.size(), nullptr, err, sizeof err);
    if (n == INT32_MIN) { log.line(std::string("chat template: ") + err); throw Problem{ 400, "template_error", "The model's chat template cannot represent this request." }; }
    if (n < 0 || (uint32_t) n >= opt.context) throw Problem{ 400, "context_length_exceeded", "This request exceeds the available context size (" + std::to_string(opt.context) + " tokens): the prompt has " + std::to_string(std::abs(n)) + "." };
    out.resize((size_t) n); return out;
}

// ---- reading a request ----

namespace {
struct Bad { std::string message; };
double number(const json & j, const char * key, double low, double high, double otherwise, bool whole = false) {
    if (!j.contains(key) || j[key].is_null()) return otherwise;
    const double d = j[key].is_number() ? j[key].get<double>() : NAN;
    if (!std::isfinite(d) || d < low || d > high || (whole && d != std::floor(d))) { char b[200]; snprintf(b, sizeof b, "'%s' has to be a %s from %.15g to %.15g.", key, whole ? "whole number" : "number", low, high); throw Bad{ b }; }
    return d;
}
bool truth(const json & j, const char * key) { if (!j.contains(key) || j[key].is_null()) return false; if (!j[key].is_boolean()) throw Bad{ std::string("'") + key + "' has to be true or false." }; return j[key].get<bool>(); }
std::string text_of(const json & c) { // a text or a list of text parts
    if (c.is_null()) return "";
    if (c.is_string()) return c.get<std::string>();
    if (!c.is_array()) throw Bad{ "The content of a message has to be a text or a list of text parts." };
    std::string s;
    for (const auto & p : c) { if (!p.is_object() || !p.contains("type") || p["type"] != "text" || !p.contains("text") || !p["text"].is_string()) throw Bad{ "This model takes only text; a message holds another kind of content." }; s += p["text"].get<std::string>(); }
    return s;
}
json message_of(const json & m) {
    if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) throw Bad{ "Every message has to be an object with a role." };
    std::string role = m["role"].get<std::string>(); if (role == "developer") role = "system";
    if (role != "system" && role != "user" && role != "assistant" && role != "tool") throw Bad{ "The roles are system, developer, user, assistant and tool." };
    json o = { { "role", role }, { "content", text_of(m.contains("content") ? m["content"] : json(nullptr)) } };
    for (const char * k : { "tool_call_id", "name" }) if (m.contains(k) && m[k].is_string()) o[k] = m[k];
    if (role != "assistant") return o;
    for (const char * k : { "reasoning_content", "reasoning" }) if (m.contains(k) && m[k].is_string() && !m[k].get<std::string>().empty()) { o["reasoning_content"] = m[k]; break; }
    if (m.contains("tool_calls") && !m["tool_calls"].is_null()) {
        if (!m["tool_calls"].is_array()) throw Bad{ "'tool_calls' has to be a list." };
        json list = json::array();
        for (const auto & c : m["tool_calls"]) {
            if (!c.is_object() || !c.contains("function") || !c["function"].is_object() || !c["function"].contains("name") || !c["function"]["name"].is_string()) throw Bad{ "Every tool call needs a function with a name." };
            json a = c["function"].contains("arguments") ? c["function"]["arguments"] : json::object();
            if (a.is_string()) { const std::string s = a.get<std::string>(); a = s.empty() ? json::object() : json::parse(s, nullptr, false); if (!a.is_object()) a = { { "arguments", s } }; } // templates want an object
            else if (!a.is_object()) throw Bad{ "The arguments of a tool call have to be a JSON object as text." };
            json x = { { "type", "function" }, { "function", { { "name", c["function"]["name"] }, { "arguments", a } } } }; if (c.contains("id") && c["id"].is_string()) x["id"] = c["id"]; list.push_back(x);
        }
        if (!list.empty()) o["tool_calls"] = list;
    }
    return o;
}
// The efforts clients send, in the words of our models' templates.
std::string effort_of(const json & e) {
    if (e.is_string()) { const std::string s = e.get<std::string>(); if (s == "none" || s == "off") return "off"; if (s == "minimal" || s == "low") return "low"; if (s == "medium" || s == "high") return "high"; if (s == "xhigh" || s == "max") return "xhigh"; }
    throw Bad{ "'reasoning_effort' is one of none, minimal, low, medium, high and xhigh." };
}
} // namespace

void Api::generate(const HttpRequest & r, const Reply & a, bool chat) {
    if (service.state() != Service::READY) throw Problem{ 503, "not_ready", service.state() == Service::LOADING ? "The model is still being loaded." : "The engine is not running." };
    if (json_depth(r.body) > 64) throw Problem{ 400, "bad_request", "The request is nested more than 64 levels deep." };
    const json j = json::parse(r.body, nullptr, false); if (!j.is_object()) throw Problem{ 400, "bad_request", "The request is not a JSON object." };
    auto job = std::make_unique<Job>(); std::shared_ptr<Stream> s;
    try {
        static const std::set<std::string> known = { "model", "messages", "prompt", "stream", "stream_options", "max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k", "min_p", "seed", "stop", "tools", "tool_choice", "reasoning_effort", "chat_template_kwargs", "presence_penalty", "repeat_penalty", "repetition_penalty", "n", "logprobs", "response_format", "user", "store", "metadata", "parallel_tool_calls" };
        for (const auto & [k, x] : j.items()) { (void) x; static std::set<std::string> told; if (!known.count(k) && told.size() < 50 && told.insert(k).second) log.line("the request field \"" + printable(k, 60) + "\" is not used"); }
        if (j.contains("model") && !j["model"].is_null() && j["model"] != opt.model_id) throw Problem{ 404, "model_not_found", "This server has only the model " + opt.model_id + "." };
        if (number(j, "n", 1, 128, 1, true) != 1) throw Bad{ "'n' can only be 1." };
        if (j.contains("logprobs") && !j["logprobs"].is_null() && j["logprobs"] != false) throw Bad{ "'logprobs' is not available." };
        if (j.contains("response_format") && !j["response_format"].is_null() && !(j["response_format"].is_object() && j["response_format"].value("type", json("")) == "text")) throw Bad{ "Only the response format text is available." };
        Sampling & p = job->sampling; p = opt.sampling;
        p.temp = number(j, "temperature", 0, 100, p.temp); p.top_p = number(j, "top_p", 0, 1, p.top_p); p.top_k = (int) number(j, "top_k", -1, 1000000, p.top_k, true); p.min_p = number(j, "min_p", 0, 1, p.min_p);
        p.presence_penalty = number(j, "presence_penalty", -2, 2, p.presence_penalty); p.repeat_penalty = number(j, "repeat_penalty", 0.01, 100, number(j, "repetition_penalty", 0.01, 100, p.repeat_penalty)); p.top_k = std::max(0, p.top_k);
        const double seed = number(j, "seed", -1, 9007199254740991.0, -1, true); if (seed >= 0) p.seed = (uint64_t) seed; else if (opt.random_seed && getrandom(&p.seed, sizeof p.seed, 0) != (ssize_t) sizeof p.seed) throw std::runtime_error("no random numbers");
        std::vector<std::string> stop;
        if (j.contains("stop") && !j["stop"].is_null()) { const json l = j["stop"].is_array() ? j["stop"] : json::array({ j["stop"] }); if (l.size() > 16) throw Bad{ "'stop' takes at most 16 texts." }; for (const auto & x : l) { if (!x.is_string() || x.get<std::string>().empty() || x.get<std::string>().size() > 256) throw Bad{ "'stop' takes texts of 1 to 256 bytes." }; stop.push_back(x.get<std::string>()); } }
        std::unique_ptr<Answer> parts;
        if (chat) {
            if (!j.contains("messages") || !j["messages"].is_array() || j["messages"].empty()) throw Bad{ "'messages' has to be a list with at least one message." };
            if (j["messages"].size() > 20000) throw Bad{ "'messages' takes at most 20,000 messages." };
            json messages = json::array(), tools = json::array(), vars = json::object(); for (const auto & m : j["messages"]) messages.push_back(message_of(m));
            if (j.contains("tools") && !j["tools"].is_null()) {
                if (!j["tools"].is_array() || j["tools"].size() > 512) throw Bad{ "'tools' has to be a list of at most 512 tools." };
                for (const auto & t : j["tools"]) { if (!t.is_object() || t.value("type", json("function")) != "function" || !t.contains("function") || !t["function"].is_object() || !t["function"].contains("name") || !t["function"]["name"].is_string()) throw Bad{ "Every tool has to be a function with a name." }; tools.push_back(t); }
            }
            if (j.contains("tool_choice") && !j["tool_choice"].is_null()) { if (j["tool_choice"] == "none") tools = json::array(); else if (j["tool_choice"] != "auto") throw Bad{ "'tool_choice' can only be auto or none." }; }
            std::string effort = opt.effort; bool asked = false;
            if (j.contains("chat_template_kwargs") && !j["chat_template_kwargs"].is_null()) {
                if (!j["chat_template_kwargs"].is_object()) throw Bad{ "'chat_template_kwargs' has to be an object." };
                for (const auto & [k, x] : j["chat_template_kwargs"].items()) {
                    if (k == "reasoning_effort") { effort = effort_of(x); asked = true; }
                    else if ((k == "enable_thinking" || k == "preserve_thinking") && x.is_boolean()) vars[k] = x;
                    else throw Bad{ "'chat_template_kwargs' takes only enable_thinking, preserve_thinking (true or false) and reasoning_effort." };
                }
            }
            if (j.contains("reasoning_effort") && !j["reasoning_effort"].is_null()) { effort = effort_of(j["reasoning_effort"]); asked = true; }
            if (vars.contains("enable_thinking")) { if (vars["enable_thinking"] == false) { effort = "off"; vars.erase("enable_thinking"); } else if (effort == "off") { if (asked) throw Bad{ "'enable_thinking' and 'reasoning_effort' contradict each other." }; effort.clear(); } }
            job->prompt = render(messages, tools, effort, vars); parts = std::make_unique<Answer>(v, marks, tools, stop, job->prompt);
        } else {
            const json q = j.contains("prompt") ? j["prompt"].is_array() && j["prompt"].size() == 1 ? j["prompt"][0] : j["prompt"] : json(nullptr); if (!q.is_string() || q.get<std::string>().empty()) throw Bad{ "'prompt' has to be one text." };
            const std::string t = q.get<std::string>(); job->prompt.resize(opt.context); const int32_t n = he_vocab_encode(v, t.data(), t.size(), 0, job->prompt.data(), (int32_t) opt.context);
            if (n < 0 || (uint32_t) n >= opt.context) throw Problem{ 400, "context_length_exceeded", "This request exceeds the available context size (" + std::to_string(opt.context) + " tokens): the prompt has " + std::to_string(std::abs(n)) + "." };
            job->prompt.resize((size_t) n); parts = std::make_unique<Answer>(v, stop);
        }
        s = std::make_shared<Stream>(a, std::move(*parts)); s->chat = chat; s->live = truth(j, "stream");
        if (j.contains("stream_options") && !j["stream_options"].is_null()) { if (!j["stream_options"].is_object()) throw Bad{ "'stream_options' has to be an object." }; s->usage = truth(j["stream_options"], "include_usage"); }
        const uint32_t room = opt.context - (uint32_t) job->prompt.size();
        job->most = std::min(room, (uint32_t) number(j, j.contains("max_completion_tokens") && !j["max_completion_tokens"].is_null() ? "max_completion_tokens" : "max_tokens", 1, 1e9, opt.predict, true));
    } catch (const Bad & b) { throw Problem{ 400, "invalid_value", b.message }; }
    s->id = random_id(chat ? "chatcmpl-" : "cmpl-"); s->model = opt.model_id; s->created = time(nullptr);

    job->owner = "owner"; const std::string who = r.client; const auto since = Clock::now();
    job->wanted = [a] { return !a->closed(); };
    job->tokens = [s](const uint32_t * t, size_t n) { const std::lock_guard<std::mutex> hold(s->lock); for (size_t i = 0; i < n && !s->answer.stopped(); i++) s->give(s->answer.take(t[i])); return !s->answer.stopped(); };
    job->done = [this, s, who, chat, since](const hx_done & d, const std::string & failure) {
        const std::lock_guard<std::mutex> hold(s->lock); s->over = true; const bool stopped = s->answer.stopped(); std::string why;
        if (!failure.empty()) why = "failed"; else if (d.why == HX_CANCELLED && !stopped) why = "cancelled"; else why = d.why == HX_LENGTH && !stopped ? "length" : "stop";
        if (why == "stop" || why == "length") {
            s->give(s->answer.finish()); if (why == "stop" && s->answer.called()) why = "tool_calls";
            const json usage = { { "prompt_tokens", d.prompt }, { "completion_tokens", d.made }, { "total_tokens", d.prompt + d.made }, { "prompt_tokens_details", { { "cached_tokens", d.reused } } } }, timings = speeds(d);
            if (s->live) {
                s->open(); json last = s->chunk(json::object(), why); last["timings"] = timings; s->event(last);
                if (s->usage) { json u = s->chunk(json::object(), nullptr); u["choices"] = json::array(); u["usage"] = usage; s->event(u); }
                s->reply->write("data: [DONE]\n\n"); s->reply->end();
            } else {
                json m = { { "role", "assistant" }, { "content", s->text.empty() && !s->calls.empty() ? json(nullptr) : json(s->text) } }; if (!s->reasoning.empty()) m["reasoning_content"] = s->reasoning; if (!s->calls.empty()) m["tool_calls"] = s->calls;
                json c = { { "index", 0 } }; if (chat) c["message"] = m; else c["text"] = s->text; c["finish_reason"] = why;
                s->reply->send(200, "application/json", compact({ { "id", s->id }, { "object", chat ? "chat.completion" : "text_completion" }, { "created", s->created }, { "model", s->model }, { "choices", json::array({ c }) }, { "usage", usage }, { "timings", timings } }) + "\n");
            }
        } else {
            const std::string text = failure.empty() ? "The answer was cancelled." : failure;
            if (s->reply->begun()) { s->event(json::parse(error_body("server_error", "engine_error", text))); s->reply->end(); }
            else answer_error(s->reply, failure.empty() ? 503 : 500, "engine_error", text);
        }
        const uint32_t fresh = d.prompt > d.reused ? d.prompt - d.reused : 0;
        char b[300]; snprintf(b, sizeof b, " %s: prompt %u (reused %u) at %.0f tokens/s, answer %u at %.1f tokens/s, %.1f s, %s", chat ? "chat" : "completion", d.prompt, d.reused, a_second(fresh, d.read_ms), d.made, a_second(d.made, d.answer_ms), std::chrono::duration<double>(Clock::now() - since).count(), why.c_str());
        if (!d.made && d.why == HX_CANCELLED) snprintf(b, sizeof b, " %s: prompt %u (reused %u), cancelled while it was read, after %.1f s", chat ? "chat" : "completion", d.prompt, d.reused, d.read_ms / 1e3); // how far it came, the engine does not say
        log.line(who + b, true);
    };
    { const std::lock_guard<std::mutex> hold(lock); streams.push_back(s); }
    switch (service.add(std::move(job))) {
        case Service::TAKEN: return;
        case Service::FULL: throw Problem{ 429, "queue_full", "Too many requests are waiting. Try again shortly." };
        default: throw Problem{ 503, "not_ready", "The engine is not ready." };
    }
}

} // namespace hexed
