// Pi-Bolt as the program to talk to in "hexed here": found, given a settings folder of its own, started and watched.
#pragma once
#include "sandbox.h"
#include "settings.h"
#include <memory>
#include <atomic>
#include <mutex>
#include <termios.h>

namespace hexed {

struct PiBolt { std::string program, version; };
// The installed Pi-Bolt. Throws Refusal with NO_HARNESS and says how to get it.
PiBolt find_pi_bolt();
// Options after "--" that hexed sets itself are refused.
void check_pi_arguments(const std::vector<std::string> & args);

struct PiSetup {
    std::string chats, folder, url, model;    // Pi's settings folder; the server's address with /v1; the model's name
    long long context = 0, predict = 0;
    bool levels = true;                // the model knows several efforts, not only on and off
    std::string effort;                // as set for the server, or empty
    int port = 0; std::string run_folder; // for the sandbox
};
// Writes models.json and the panel, and the compaction for this model into settings.json. Everything else there stays as it is.

class Harness {
  public:
    Harness(PiBolt p, PiSetup s, std::string key, const Config & c, std::function<void(const std::string &)> log);
    const std::string & limits() const { return told; } // what Pi can reach, for people
    ~Harness();
    // Starts Pi on this terminal and returns when it has ended: its exit code, or 128 + signal.
    // Has to run on a thread that lives as long as Pi does.
    int run();
    bool running() const { return pid > 0; }
    // Ends Pi: politely, after three seconds by force. Returns when it is gone. A later run() does nothing.
    void end();
  private:
    int run(std::vector<std::string> command);
    std::vector<std::string> shell; bool beside = false; // the Terminal tab; with a sidebar
    PiBolt pi; PiSetup setup; std::string key, copy; /* the settings folder as Pi sees it in the sandbox */ std::vector<std::string> args; std::map<std::string, std::string> env;
    std::string told; std::unique_ptr<WebFilter> filter; std::unique_ptr<Relay> server, web; int life = -1, life_client = -1;
    std::mutex lock; std::atomic<int> pid{ 0 }; bool ended = false;
};

} // namespace hexed
