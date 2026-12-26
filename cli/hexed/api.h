// The server's interface, in the form of OpenAI's: what clients may ask and what they get.
#pragma once
#include "answer.h"
#include "http.h"
#include "service.h"
#include <deque>

namespace hexed {

class Api {
  public:
    struct Options {
        std::string model_id, key;          // key "": none is needed
        std::string host; int port = 0; bool loopback = true;
        std::string chat_template;          // "": the model's own
        std::string effort, vars;           // as set for the server
        std::string power;                  // the DSP's power mode, for the monitor
        Sampling sampling; bool random_seed = true;
        uint32_t context = 0, predict = 0;
    };
    // Tries the chat template once and throws Refusal if it does not work.
    Api(Options o, const he_vocab * v, Service & s, Log & l);
    ~Api();
    void attach(HttpServer & h);            // sets the server's callbacks
    void set_port(int port) { opt.port = port; }
    json status() const;

  private:
    struct Problem { int status; std::string code, message; };
    struct Stream;
    struct Work { HttpRequest request; Reply reply; };
    Options opt; const he_vocab * v; const Markers marks; Service & service; Log & log; long long born;
    std::mutex lock; std::condition_variable changed; std::deque<Work> work; bool ending = false; std::thread worker;
    std::list<std::weak_ptr<Stream>> streams; mutable std::mutex count_lock; uint64_t wrong_keys = 0; std::chrono::steady_clock::time_point told_wrong_key;

    bool head(const HttpRequest & r, const Reply & a);
    void request(HttpRequest r, const Reply & a);
    void tick();
    void prepare();                         // the thread that reads and renders requests
    void generate(const HttpRequest & r, const Reply & a, bool chat);
    std::vector<uint32_t> render(const json & messages, const json & tools, const std::string & effort, const json & vars) const;
};

bool same_key(const std::string & a, const std::string & b); // in constant time
// The deepest nesting of a JSON text, found without recursion.
int json_depth(const std::string & s);

} // namespace hexed
