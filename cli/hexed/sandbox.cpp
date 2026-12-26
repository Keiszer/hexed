#include "sandbox.h"
#include "settings.h"
#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <ifaddrs.h>
#include <netdb.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

namespace hexed {

// ---- passing connections on ----

Relay::Relay(int l, std::function<void(Relay &, int)> h, size_t m) : listener(l), handle(std::move(h)), most(m) {
    worker = std::thread([this] {
        while (!ending) {
            pollfd p = { listener, POLLIN, 0 }; if (poll(&p, 1, 200) <= 0) continue;
            const int c = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC); if (c < 0) continue;
            if (count >= most) { close(c); continue; }
            count++; std::thread([this, c] { try { handle(*this, c); } catch (const std::exception &) {} close(c); count--; }).detach();
        }
    });
}
Relay::~Relay() { stop(); }
void Relay::stop() { ending = true; if (worker.joinable()) worker.join(); while (count) usleep(20000); if (listener >= 0) { close(listener); listener = -1; } }

void Relay::pump(int a, int b) {
    int from[2] = { a, b }; std::string wait[2]; bool open[2] = { true, true }; char buf[32768];
    for (const int f : from) fcntl(f, F_SETFL, fcntl(f, F_GETFL) | O_NONBLOCK);
    while (!ending && (open[0] || open[1] || !wait[0].empty() || !wait[1].empty())) {
        pollfd p[2]; // wait[i] came from from[i] and goes to the other one
        for (int i = 0; i < 2; i++) p[i] = { from[i], (short) ((open[i] && wait[i].empty() ? POLLIN : 0) | (!wait[1 - i].empty() ? POLLOUT : 0)), 0 };
        if (poll(p, 2, 200) <= 0) continue;
        for (int i = 0; i < 2; i++) {
            if (open[i] && wait[i].empty() && (p[i].revents & (POLLIN | POLLHUP | POLLERR))) {
                const ssize_t n = recv(from[i], buf, sizeof buf, 0);
                if (n > 0) wait[i].assign(buf, (size_t) n); else if (n == 0) { open[i] = false; shutdown(from[1 - i], SHUT_WR); } else if (errno != EAGAIN && errno != EINTR) return;
            }
            if (!wait[i].empty()) { const ssize_t n = send(from[1 - i], wait[i].data(), wait[i].size(), MSG_NOSIGNAL); if (n > 0) wait[i].erase(0, (size_t) n); else if (errno != EAGAIN && errno != EINTR) return; }
        }
    }
}

static sockaddr_un unix_address(const std::string & path) { sockaddr_un a = {}; a.sun_family = AF_UNIX; if (path.size() >= sizeof a.sun_path) throw Refusal("the path " + printable(path) + " is too long for a socket"); memcpy(a.sun_path, path.c_str(), path.size()); return a; }
static sockaddr_in local_address(int port) { sockaddr_in a = {}; a.sin_family = AF_INET; a.sin_port = htons((uint16_t) port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); return a; }
int listen_unix(const std::string & path) {
    const sockaddr_un a = unix_address(path); unlink(path.c_str()); const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0 || bind(fd, (const sockaddr *) &a, sizeof a) || chmod(path.c_str(), 0600) || listen(fd, 32)) throw Refusal("cannot make the socket " + printable(path) + ": " + strerror(errno));
    return fd;
}
int listen_tcp(int port) { const sockaddr_in a = local_address(port); const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0); if (fd < 0 || bind(fd, (const sockaddr *) &a, sizeof a) || listen(fd, 32)) { if (fd >= 0) close(fd); return -1; } return fd; }
int connect_unix(const std::string & path) { const sockaddr_un a = unix_address(path); const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0); if (fd >= 0 && connect(fd, (const sockaddr *) &a, sizeof a)) { close(fd); return -1; } return fd; }
int connect_tcp(int port) { const sockaddr_in a = local_address(port); const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0); if (fd >= 0 && connect(fd, (const sockaddr *) &a, sizeof a)) { close(fd); return -1; } return fd; }

// ---- the web ----

static bool in_net(const unsigned char * a, const unsigned char * net, const unsigned char * mask, size_t n) { for (size_t i = 0; i < n; i++) if ((a[i] ^ net[i]) & mask[i]) return false; return true; }

bool is_public_address(const void * p) {
    const auto * s = (const sockaddr *) p; const bool six = s->sa_family == AF_INET6; if (!six && s->sa_family != AF_INET) return false;
    const auto * b = six ? (const unsigned char *) &((const sockaddr_in6 *) p)->sin6_addr : (const unsigned char *) &((const sockaddr_in *) p)->sin_addr;
    if (six) {
        if ((b[0] & 0xE0) != 0x20) return false;                                            // only 2000::/3 is public: no local, private or translated addresses
        if ((b[0] == 0x20 && b[1] == 0x02) || (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0 && b[3] < 2)) return false; // tunnels that hold another address
    } else {
        const uint32_t a = (uint32_t) b[0] << 24 | (uint32_t) b[1] << 16 | (uint32_t) b[2] << 8 | b[3];
        static const struct { uint32_t net; int bits; } no[] = { { 0, 8 }, { 0x0A000000, 8 }, { 0x64400000, 10 }, { 0x7F000000, 8 }, { 0xA9FE0000, 16 }, { 0xAC100000, 12 }, { 0xC0000000, 24 }, { 0xC0000200, 24 }, { 0xC0A80000, 16 }, { 0xC6120000, 15 }, { 0xE0000000, 3 } };
        for (const auto & x : no) if ((a ^ x.net) >> (32 - x.bits) == 0) return false;
    }
    // Devices at home can have public addresses too, so everything in our own networks is refused.
    ifaddrs * l = nullptr; bool own = false; if (getifaddrs(&l)) return false;
    for (const ifaddrs * i = l; i && !own; i = i->ifa_next) if (i->ifa_addr && i->ifa_netmask && i->ifa_addr->sa_family == s->sa_family)
        own = six ? in_net(b, (const unsigned char *) &((sockaddr_in6 *) i->ifa_addr)->sin6_addr, (const unsigned char *) &((sockaddr_in6 *) i->ifa_netmask)->sin6_addr, 16) || in_net(b, (const unsigned char *) &((sockaddr_in6 *) i->ifa_addr)->sin6_addr, (const unsigned char *) "\xff\xff\xff\xff\xff\xff\xff\xff\0\0\0\0\0\0\0", 16)
                  : in_net(b, (const unsigned char *) &((sockaddr_in *) i->ifa_addr)->sin_addr, (const unsigned char *) &((sockaddr_in *) i->ifa_netmask)->sin_addr, 4);
    freeifaddrs(l); return !own;
}

WebFilter::WebFilter(std::vector<std::string> s, std::function<void(const std::string &)> l) : sites(std::move(s)), log(std::move(l)) {}
bool WebFilter::valid_site(const std::string & s) {
    if (s == "*") return true;
    return s.size() >= 3 && s.size() <= 253 && s.find('.') != std::string::npos && s[0] != '.' && s.back() != '.' && s.find("..") == std::string::npos && s.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-.") == std::string::npos && s.find_first_not_of("0123456789.") != std::string::npos;
}
bool WebFilter::allowed(const std::string & h) const {
    if (!valid_site(h) || h == "*") return false; // no bare addresses, only names
    for (const auto & s : sites) if (s == "*" || h == s || (h.size() > s.size() + 1 && h[h.size() - s.size() - 1] == '.' && h.compare(h.size() - s.size(), s.size(), s) == 0)) return true;
    return false;
}
void WebFilter::tell(const std::string & what) { { const std::lock_guard<std::mutex> hold(lock); if (told.size() > 2000 || !told.insert(what).second) return; } log("web: " + what); }

static void refuse_web(int fd, int status, const std::string & why) {
    const std::string b = "hexed: " + why + "\n", t = "HTTP/1.1 " + std::to_string(status) + " Refused by hexed\r\nContent-Type: text/plain\r\nContent-Length: " + std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b;
    const ssize_t n = send(fd, t.data(), t.size(), MSG_NOSIGNAL); (void) n; shutdown(fd, SHUT_WR); pollfd p = { fd, POLLIN, 0 }; char x[4096]; for (int i = 0; i < 50 && poll(&p, 1, 200) > 0 && recv(fd, x, sizeof x, 0) > 0; i++) {}
}

void WebFilter::serve(Relay & r, int client) {
    std::string in; char buf[4096]; size_t e;
    for (int i = 0; (e = in.find("\r\n\r\n")) == std::string::npos;) { pollfd p = { client, POLLIN, 0 }; if (in.size() > 65536 || i++ > 200 || poll(&p, 1, 10000) <= 0) return; const ssize_t n = recv(client, buf, sizeof buf, 0); if (n <= 0) return; in.append(buf, (size_t) n); }
    std::string first = in.substr(0, in.find("\r\n")); const size_t a = first.find(' '), b = first.rfind(' '); if (a == std::string::npos || a == b) return refuse_web(client, 400, "this is not a proxy request");
    const std::string method = first.substr(0, a); std::string target = first.substr(a + 1, b - a - 1), path; const bool tunnel = method == "CONNECT";
    if (!tunnel) { if (strncasecmp(target.c_str(), "http://", 7)) return refuse_web(client, 400, "only http and https addresses can be reached"); target.erase(0, 7); const size_t s = target.find_first_of("/?"); path = s == std::string::npos ? "/" : target.substr(s); if (path[0] == '?') path = "/" + path; if (s != std::string::npos) target.resize(s); if (target.find('@') != std::string::npos) return refuse_web(client, 400, "this address is not valid"); }
    std::string host = target, port = tunnel ? "443" : "80"; const size_t c = target.rfind(':'); if (c != std::string::npos) { host = target.substr(0, c); port = target.substr(c + 1); }
    for (char & x : host) x = (char) tolower((unsigned char) x);
    if (!host.empty() && host.back() == '.') host.pop_back();
    const std::string shown = printable(host, 100);
    if (port != (tunnel ? "443" : "80") && !(tunnel && ssh && port == "22")) { tell("refused " + shown + " port " + printable(port, 10)); return refuse_web(client, 403, "only the usual ports for http and https are open"); }
    if (!allowed(host)) { tell("refused " + shown); return refuse_web(client, 403, shown + " is not on the list of allowed websites (\"harness\": {\"sites\": [...]} in the config file of hexed)"); }
    addrinfo want = {}, * all = nullptr; want.ai_socktype = SOCK_STREAM; if (getaddrinfo(host.c_str(), port.c_str(), &want, &all)) return refuse_web(client, 502, "there is no website called " + shown);
    int up = -1; bool home = false; // connected to the very address that was checked, so a name cannot change in between
    for (const addrinfo * i = all; i && up < 0; i = i->ai_next) {
        if (!is_public_address(i->ai_addr)) { home = true; continue; }
        up = socket(i->ai_family, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0); if (up < 0) continue;
        if (connect(up, i->ai_addr, i->ai_addrlen) && errno == EINPROGRESS) { pollfd p = { up, POLLOUT, 0 }; int err = 1; socklen_t n = sizeof err; if (poll(&p, 1, 10000) > 0) getsockopt(up, SOL_SOCKET, SO_ERROR, &err, &n); if (err) { close(up); up = -1; } }
    }
    freeaddrinfo(all);
    if (up < 0) { tell("refused " + shown + (home ? ", its address is in a private network" : ", no connection")); return refuse_web(client, home ? 403 : 502, home ? shown + " leads into a private network" : shown + " cannot be reached"); }
    tell("allowed " + shown); std::string rest = in.substr(e + 4);
    if (tunnel) { const char ok[] = "HTTP/1.1 200 Connection established\r\n\r\n"; if (send(client, ok, sizeof ok - 1, MSG_NOSIGNAL) < 0) { close(up); return; } }
    else {
        std::string head = method + " " + path + " HTTP/1.1\r\n"; // for the site: without the proxy's own headers, one request per connection
        for (size_t i = in.find("\r\n") + 2; i < e;) { size_t n = in.find("\r\n", i); if (n == std::string::npos || n > e) n = e; const std::string l = in.substr(i, n - i); if (strncasecmp(l.c_str(), "proxy-", 6) && strncasecmp(l.c_str(), "connection:", 11) && strncasecmp(l.c_str(), "host:", 5)) head += l + "\r\n"; i = n + 2; }
        rest = head + "Host: " + host + "\r\nConnection: close\r\n\r\n" + rest;
    }
    for (size_t at = 0; at < rest.size();) { const ssize_t n = send(up, rest.data() + at, rest.size() - at, MSG_NOSIGNAL); if (n > 0) at += (size_t) n; else if (errno == EAGAIN) { pollfd p = { up, POLLOUT, 0 }; if (poll(&p, 1, 10000) <= 0) break; } else break; }
    r.pump(client, up); close(up);
}

// ---- the box ----

static constexpr const char * DOORS = "/run/hexed";

std::vector<std::string> box_command(const Box & b, const std::vector<std::string> & args, std::map<std::string, std::string> & env) {
    if (b.web) { for (const char * k : { "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY" }) env[k] = "http://127.0.0.1:1080"; for (const char * k : { "no_proxy", "NO_PROXY" }) env[k] = "127.0.0.1,localhost"; }
    char self[PATH_MAX]; const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1); if (n <= 0) throw Refusal("cannot find my own program"); self[n] = 0;
    std::vector<std::string> c = { "/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--disable-userns", "--unshare-user", "--cap-drop", "ALL", "--hostname", "hexed-box", "--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc", "--proc", "/proc", "--dev", "/dev" };
    const auto add = [&](std::initializer_list<std::string> l) { c.insert(c.end(), l); };
    for (const char * l : { "/bin", "/sbin", "/lib", "/lib64" }) { char t[PATH_MAX]; const ssize_t k = readlink(l, t, sizeof t - 1); if (k > 0) add({ "--symlink", std::string(t, (size_t) k), l }); else add({ "--ro-bind-try", l, l }); }
    int old = 1; if (FILE * f = fopen("/proc/sys/dev/tty/legacy_tiocsti", "re")) { if (fscanf(f, "%d", &old) != 1) old = 1; fclose(f); }
    if (old) add({ "--new-session" }); // older kernels let a program type into its terminal; without a session of its own Ctrl-Z works
    add({ "--bind", b.scratch, "/tmp", "--bind", b.home, env.at("HOME") });
    add({ "--unsetenv", "XDG_STATE_HOME", "--unsetenv", "HEXED_SYS" }); // only for the monitor beside Pi
    for (const auto & p : b.read) add({ "--ro-bind", p, p });
    for (const auto & p : b.lent) add({ "--ro-bind", p, p });
    if (!b.gh.empty()) add({ "--ro-bind", b.gh, "/run/bin/gh" });
    if (!b.agent.empty()) add({ "--bind", b.agent, "/run/ssh-agent" });
    for (const auto & p : b.write) add({ "--bind", p, p });
    for (const auto & p : b.own) add({ "--bind", p.first, p.second });
    for (const auto & p : b.fixed) add({ "--ro-bind", p.first, p.second });
    add({ "--bind", b.project, b.project });
    // What Git runs by itself, later and outside the box, stays as it is.
    for (const char * g : { "/.git/hooks", "/.git/config" }) add({ "--ro-bind-try", b.project + g, b.project + g });
    add({ "--ro-bind", b.doors, DOORS, "--ro-bind", self, "/run/hexed-inside", "--remount-ro", "/", "--chdir", b.project });
    add({ "/run/hexed-inside", "--inside-box", std::to_string(b.port), b.web ? "1080" : "0" }); c.insert(c.end(), args.begin(), args.end());
    return c;
}

int run_inside_tunnel(const std::vector<std::string> & args) {
    if (args.size() != 2 || access(DOORS, F_OK)) throw Refusal("this option is only for hexed itself");
    const int fd = connect_unix(std::string(DOORS) + "/web"); if (fd < 0) throw Refusal("the sandbox has no network");
    const std::string q = "CONNECT " + args[0] + ":" + args[1] + " HTTP/1.1\r\n\r\n"; std::string in; char b[32768]; if (send(fd, q.data(), q.size(), MSG_NOSIGNAL) < 0) return 1;
    while (in.find("\r\n\r\n") == std::string::npos) { const ssize_t n = recv(fd, b, 1, 0); if (n <= 0 || in.size() > 4096) return 1; in += b[0]; }
    if (in.compare(0, 12, "HTTP/1.1 200")) { const ssize_t n = recv(fd, b, sizeof b, 0); fwrite(b, 1, n > 0 ? (size_t) n : 0, stderr); return 1; }
    pollfd p[2] = { { 0, POLLIN, 0 }, { fd, POLLIN, 0 } };
    for (;;) {
        if (poll(p, 2, -1) < 0) { if (errno == EINTR) continue; return 1; }
        for (int i = 0; i < 2; i++) if (p[i].revents) {
            const ssize_t n = read(p[i].fd, b, sizeof b); if (n <= 0) { if (i) return 0; shutdown(fd, SHUT_WR); p[0].fd = -1; continue; }
            for (ssize_t at = 0; at < n;) { const ssize_t k = write(i ? 1 : fd, b + at, (size_t) (n - at)); if (k <= 0) return 1; at += k; }
        }
    }
}

int run_inside_box(const std::vector<std::string> & args) {
    if (args.size() < 3 || access(DOORS, F_OK)) throw Refusal("this option is only for hexed itself");
    signal(SIGPIPE, SIG_IGN); std::vector<std::unique_ptr<Relay>> relays; const int ports[2] = { atoi(args[0].c_str()), atoi(args[1].c_str()) }; const char * names[2] = { "/server", "/web" };
    for (int i = 0; i < 2; i++) if (ports[i]) {
        const int l = listen_tcp(ports[i]); if (l < 0) throw Refusal("cannot open a door of the sandbox"); const std::string path = std::string(DOORS) + names[i];
        relays.push_back(std::make_unique<Relay>(l, [path](Relay & r, int c) { const int up = connect_unix(path); if (up >= 0) { r.pump(c, up); close(up); } }));
    }
    const int life = connect_unix(std::string(DOORS) + "/life"); // closed from outside when Pi should end
    std::vector<char *> argv; for (size_t i = 2; i < args.size(); i++) argv.push_back(const_cast<char *>(args[i].c_str())); argv.push_back(nullptr);
    const pid_t child = fork(); if (child == 0) { signal(SIGPIPE, SIG_DFL); execv(argv[0], argv.data()); _exit(127); }
    if (child < 0) return 126;
    signal(SIGINT, SIG_IGN); signal(SIGQUIT, SIG_IGN); int status = 0; bool asked = false;
    for (;;) {
        const pid_t r = waitpid(child, &status, WNOHANG); if (r == child || (r < 0 && errno != EINTR)) break;
        pollfd p = { asked ? -1 : life, POLLIN, 0 }; char x;
        if (poll(&p, 1, 50) > 0 && recv(life, &x, 1, 0) <= 0) { asked = true; kill(child, SIGTERM); }
    }
    fflush(stdout); _exit(WIFSIGNALED(status) ? 128 + WTERMSIG(status) : WEXITSTATUS(status)); // the relays need no orderly end
}

} // namespace hexed
