// The engine process, the requests waiting for it, and the conversations it holds.
#pragma once
#include "engine_protocol.h"
#include "sampler.h"
#include "settings.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <thread>

namespace hexed {

// Lines with time stamps, to a file and optionally to the terminal.
class Log {
  public:
    explicit Log(const std::string & path); // "": no file. Never empties a file, never follows a link
    ~Log();
    void line(const std::string & text, bool terminal = false);
    int fd() const { return file; }
    FILE * terminal_to = stdout;                   // where lines for the terminal go
    std::atomic<bool> quiet{ false };              // the terminal belongs to another program now
  private:
    std::mutex lock; int file = -1;
};

struct Job {
    std::vector<uint32_t> prompt;
    Sampling sampling;
    uint32_t most = 0;                             // longest answer
    std::string owner;                             // the key's name; conversations are never shared between owners
    std::function<bool()> wanted;                  // false: the client has left
    std::function<bool(const uint32_t *, size_t)> tokens; // new tokens; false: enough, end the answer
    std::function<void(const hx_done &, const std::string & failure)> done; // exactly once; failure: a short text for the client, or empty
    std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
};

class Service {
  public:
    struct Options {
        std::vector<std::string> command;          // the engine program and its arguments
        std::vector<std::string> without;          // the same without the files that were only found beside the model: tried once if the engine refuses to start with them
        std::map<std::string, std::string> env;
        size_t queue = 8, conversations = 2;
        double forget_after = 300, turn = 300;     // seconds
        std::string library, journal = "/usr/bin/journalctl"; // for the report when an engine stops
        double silence = 180;                      // an engine that says nothing for so long during a request has died
    };
    enum State { LOADING, READY, BROKEN, STOPPED };

    Service(Options o, Log & l);
    ~Service();
    void start();
    void stop();                                   // cancels what runs, ends the engine, waits for it
    enum Taken { TAKEN, FULL, NOT_READY };
    Taken add(std::unique_ptr<Job> job);
    State state() const;
    std::string trouble() const;                   // why it is BROKEN
    std::string aside_note();                      // for the start: there is too little memory to keep a second conversation; "" if there is enough, or only one is wanted
    uint32_t batch() { const std::lock_guard<std::mutex> hold(lock); return info.batch; } // the prompt batches the engine really takes
    hx_ready ready() const;
    json status() const;                           // numbers for the monitor; no texts of requests
    std::function<void()> on_state;                // called from the engine's thread after a change of state

  private:
    struct Slot { std::vector<uint32_t> tokens; size_t prompt = 0; std::string owner; std::chrono::steady_clock::time_point used; bool full = false; };
    Options opt; Log & log;
    mutable std::mutex lock; std::condition_variable changed;
    std::list<std::unique_ptr<Job>> waiting; std::vector<Slot> slots;
    State now = LOADING; std::string why; hx_ready info = {}; std::atomic<bool> ending{ false };
    std::thread worker, reporter; int fd = -1; time_t busy_from = 0; int pid = -1;
    std::vector<std::chrono::steady_clock::time_point> failures;
    // for status()
    struct { bool running = false; std::string phase = "idle"; uint32_t prompt = 0, read = 0, reused = 0, made = 0, most = 0; double load = -1, pace = 0; size_t slot = 0; std::chrono::steady_clock::time_point since, first, heard; uint32_t loaded = 0, load_total = 0; } live;
    uint64_t requests = 0, cancelled = 0, failed = 0, prompt_tokens = 0, reused_tokens = 0, answer_tokens = 0; double read_ms = 0, answer_ms = 0; hx_done last = {};
    std::chrono::steady_clock::time_point born = std::chrono::steady_clock::now(); uint64_t number = 0; int restarts = 0;

    void work();
    void report(uint32_t prompt, uint32_t made);   // what helps to find out why an engine stopped; numbers only, no text of a chat
    bool launch();                                 // false: do not try again
    void end_engine(bool friendly);
    std::unique_ptr<Job> choose(size_t & slot);
    long held_by(const Job & j) const;
    bool answer(Job & j, size_t slot);             // false: the engine is gone
    void set(State s, const std::string & reason = "");
};

} // namespace hexed
