// Pi-Bolt or plain Pi as the program to talk to in "hexed here": found, given a settings folder of its own, started and watched.
#pragma once
#include "sandbox.h"
#include "settings.h"
#include <memory>
#include <atomic>
#include <mutex>
#include <termios.h>

namespace hexed {

inline constexpr const char * PI_BOLT = "pi-bolt", * PI_PLAIN = "pi";
struct Pi {
    std::string kind, program, version;  // PI_BOLT or PI_PLAIN; the file; name and version for people
    std::vector<std::string> start;      // how it is started: the program, for plain Pi behind Node.js
    std::vector<std::string> read;       // what the sandbox has to show of it
};
// The installed one; with both the one the user started last. wanted: PI_BOLT, PI_PLAIN or "last". Throws Refusal with NO_HARNESS and says how to get one.
Pi find_pi(const std::string & wanted);
void mark_use(const Pi & pi);            // for the next choice
// Options after "--" that hexed sets itself are refused.
void check_pi_arguments(const std::vector<std::string> & args);

struct PiSetup {
    std::string chats, folder, url, model;    // Pi's settings folder; the server's address with /v1; the model's name
    long long context = 0, predict = 0;
    bool plain = false;                // plain Pi, not Pi-Bolt
    bool levels = true;                // the model knows several efforts, not only on and off
    std::string effort;                // as set for the server, or empty
    int port = 0; std::string run_folder; // for the sandbox
};
// Writes models.json and the panel, and the compaction for this model into settings.json. Everything else there stays as it is.

class Harness {
  public:
    Harness(Pi p, PiSetup s, std::string key, const Config & c, std::function<void(const std::string &)> log);
    const std::string & limits() const { return told; } // what Pi can reach, for people
    // To be called when the model is loaded, before run(): without a sandbox, and if little memory is left, Pi's temporary files go to the disk. What was done, for people, or empty.
    std::string spare_memory();
    ~Harness();
    // Starts Pi on this terminal and returns when it has ended: its exit code, or 128 + signal.
    // Has to run on a thread that lives as long as Pi does.
    int run();
    bool running() const { return pid > 0; }
    // Ends Pi: politely, after three seconds by force. Returns when it is gone. A later run() does nothing.
    void end();
  private:
    int run(std::vector<std::string> command);
    int talk(const std::vector<std::string> & first);
    std::vector<std::string> shell, again, pick; bool talks = false, beside = false; // the Terminal tab; Pi in a new session, with its session picker; somebody is there to answer; with a sidebar
    Pi pi; PiSetup setup; std::string key, copy; /* the settings folder as Pi sees it in the sandbox */ std::vector<std::string> args; std::map<std::string, std::string> env;
    std::string told, place; /* for the list of extensions in the menu after Pi */ std::unique_ptr<WebFilter> filter; std::unique_ptr<Relay> server, web; int life = -1; std::vector<int> boxes; /* with the lock: a line to each sandbox */
    std::mutex lock; std::atomic<int> pid{ 0 }; bool ended = false;
};

} // namespace hexed
