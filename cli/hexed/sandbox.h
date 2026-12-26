// Keeps Pi, and every command it runs, away from everything but the project folder and its own settings.
// Made with bubblewrap: own files, own processes, and a network with only two doors, the hexed server and a filter for the web.
#pragma once
#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace hexed {

// Passes connections on. One thread accepts, one per connection copies.
class Relay {
  public:
    // listener: a listening socket, which the relay takes over. handle: serves one connection; it may use pump() below.
    Relay(int listener, std::function<void(Relay &, int)> handle, size_t most = 64);
    ~Relay();
    void stop();
    // Copies in both directions until both are done, or stop().
    void pump(int a, int b);
  private:
    int listener; std::function<void(Relay &, int)> handle; size_t most; std::atomic<bool> ending{ false }; std::atomic<size_t> count{ 0 }; std::thread worker;
};
int listen_unix(const std::string & path);
int listen_tcp(int port);        // on 127.0.0.1
int connect_unix(const std::string & path);
int connect_tcp(int port);       // to 127.0.0.1

// Which websites may be reached.
class WebFilter {
  public:
    WebFilter(std::vector<std::string> sites, std::function<void(const std::string &)> log);
    static bool valid_site(const std::string & s);
    bool allowed(const std::string & host) const;
    bool ssh = false;                // port 22 of the same sites is open too
    // Serves one client of an HTTP proxy.
    void serve(Relay & r, int client);
  private:
    std::vector<std::string> sites; std::function<void(const std::string &)> log; std::mutex lock; std::set<std::string> told;
    void tell(const std::string & what);
};
// Public addresses outside our own networks. a: a sockaddr of either kind.
bool is_public_address(const void * a);

struct Box {
    std::string project, home, scratch;       // the folder Pi works in; a home folder and a /tmp of its own
    std::vector<std::string> read, write;     // more folders and files
    std::vector<std::pair<std::string, std::string>> own, fixed; // folders of hexed and the places where they appear; files in them that cannot be changed
    std::vector<std::string> lent; std::string agent, gh; // of the user, read-only; the SSH agent's socket; the program gh
    std::string doors;                        // the folder with the two sockets, "server" and "web", and "life"
    int port = 0; bool web = true;
};
// The command that runs args inside the box. env is the whole environment to start it with; what the web needs is added.
std::vector<std::string> box_command(const Box & b, const std::vector<std::string> & args, std::map<std::string, std::string> & env);
// Connects a program's input and output to a site through the web door: hexed --inside-tunnel HOST PORT, for ssh.
int run_inside_tunnel(const std::vector<std::string> & args);
// What runs first inside: hexed --inside-box PORT WEBPORT PROGRAM ARGS...
int run_inside_box(const std::vector<std::string> & args);

} // namespace hexed
