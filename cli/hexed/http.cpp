#include "http.h"
#include "settings.h"
#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace hexed {

using Clock = std::chrono::steady_clock;
static constexpr size_t MOST_HEAD = 32768, MOST_WAITING = 4u << 20; // bytes of headers; bytes a client may be behind with reading

const char * status_text(int s) {
    switch (s) {
        case 200: return "OK"; case 400: return "Bad Request"; case 401: return "Unauthorized"; case 403: return "Forbidden"; case 404: return "Not Found"; case 405: return "Method Not Allowed";
        case 408: return "Request Timeout"; case 411: return "Length Required"; case 413: return "Content Too Large"; case 415: return "Unsupported Media Type"; case 421: return "Misdirected Request";
        case 429: return "Too Many Requests"; case 431: return "Request Header Fields Too Large"; case 500: return "Internal Server Error"; case 503: return "Service Unavailable"; case 505: return "HTTP Version Not Supported";
        default: return "Error";
    }
}

std::string error_body(const std::string & type, const std::string & code, const std::string & message) {
    return json({ { "error", { { "message", message }, { "type", type }, { "code", code } } } }).dump(-1, ' ', false, json::error_handler_t::replace) + "\n";
}

static std::string head_of(int status, const std::string & type, const std::string & more) {
    return "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\nContent-Type: " + type + "\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n" + more + "\r\n";
}

void HttpReply::send(int status, const std::string & type, const std::string & body, const std::string & more) {
    {
        const std::lock_guard<std::mutex> hold(lock);
        if (started || finished) return;
        started = finished = true;
        out = head_of(status, type, "Content-Length: " + std::to_string(body.size()) + "\r\n" + more) + body;
    }
    wake();
}
void HttpReply::begin(int status, const std::string & type) {
    { const std::lock_guard<std::mutex> hold(lock); if (started || finished) return; started = true; out = head_of(status, type, ""); }
    wake();
}
void HttpReply::write(const std::string & bytes) {
    {
        const std::lock_guard<std::mutex> hold(lock);
        if (finished || gone) return;
        out += bytes;
        if (out.size() > MOST_WAITING) { gone = true; out.clear(); }
    }
    wake();
}
void HttpReply::end() { { const std::lock_guard<std::mutex> hold(lock); finished = true; } wake(); }

struct HttpServer::Connection {
    int fd = -1; bool local = false;
    enum { HEAD, BODY, ANSWER, LINGER } state = HEAD;
    std::string in; size_t body_at = 0, body_size = 0, sent = 0;
    std::string going; // bytes on their way to the socket
    HttpRequest request; Reply reply = std::make_shared<HttpReply>();
    Clock::time_point since = Clock::now(), moved = since, linger_end = since;
    bool dead = false;
    ~Connection() { reply->gone = true; if (fd >= 0) close(fd); }
};

HttpServer::HttpServer(const Limits & l) : limits(l) { event_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC); if (event_fd < 0) throw Refusal("cannot start the server: " + std::string(strerror(errno))); }
HttpServer::~HttpServer() { open.clear(); for (int fd : { port_fd, local_fd, event_fd }) if (fd >= 0) close(fd); }
void HttpServer::wake() { const uint64_t one = 1; ssize_t r = write(event_fd, &one, sizeof one); (void) r; }
void HttpServer::stop() { stopping = true; wake(); }

int HttpServer::listen(const std::string & host, int port) {
    sockaddr_storage a = {}; socklen_t n; auto * v4 = (sockaddr_in *) &a; auto * v6 = (sockaddr_in6 *) &a;
    if (inet_pton(AF_INET, host == "localhost" ? "127.0.0.1" : host.c_str(), &v4->sin_addr) == 1) { v4->sin_family = AF_INET; v4->sin_port = htons((uint16_t) port); n = sizeof *v4; }
    else if (inet_pton(AF_INET6, host.c_str(), &v6->sin6_addr) == 1) { v6->sin6_family = AF_INET6; v6->sin6_port = htons((uint16_t) port); n = sizeof *v6; }
    else throw Refusal("--host takes a numeric address such as 0.0.0.0, not " + printable(host));
    port_fd = socket(a.ss_family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    const int on = 1; // allows a restart while old connections end, but never two servers on one port
    if (port_fd < 0 || setsockopt(port_fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on) || bind(port_fd, (sockaddr *) &a, n) || ::listen(port_fd, 64)) {
        if (errno == EADDRINUSE) throw Refusal("port " + std::to_string(port) + " is taken. Choose another with --port.");
        throw Refusal("cannot listen on " + printable(host) + " port " + std::to_string(port) + ": " + strerror(errno));
    }
    n = sizeof a; getsockname(port_fd, (sockaddr *) &a, &n);
    return ntohs(a.ss_family == AF_INET ? v4->sin_port : v6->sin6_port);
}

void HttpServer::listen_local(const std::string & path, std::function<std::string(const std::string &)> answer) {
    sockaddr_un a = {}; a.sun_family = AF_UNIX;
    if (path.size() >= sizeof a.sun_path) throw Refusal("the path " + printable(path) + " is too long for a socket");
    memcpy(a.sun_path, path.c_str(), path.size()); unlink(path.c_str());
    local_fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (local_fd < 0 || bind(local_fd, (sockaddr *) &a, sizeof a) || chmod(path.c_str(), 0600) || ::listen(local_fd, 8)) throw Refusal("cannot make the socket " + printable(path) + ": " + strerror(errno));
    local_answer = std::move(answer);
}

void HttpServer::accept_all(int from, bool local) {
    for (;;) {
        sockaddr_storage a = {}; socklen_t n = sizeof a;
        const int fd = accept4(from, (sockaddr *) &a, &n, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (fd < 0) return;
        auto c = std::make_unique<Connection>(); c->fd = fd; c->local = local; c->reply->wake = [this] { wake(); };
        if (local) {
            ucred who = {}; socklen_t w = sizeof who;
            if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &who, &w) || who.uid != geteuid()) continue;
        } else {
            char b[64] = ""; const int on = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
            if (a.ss_family == AF_INET) inet_ntop(AF_INET, &((sockaddr_in *) &a)->sin_addr, b, sizeof b); else inet_ntop(AF_INET6, &((sockaddr_in6 *) &a)->sin6_addr, b, sizeof b);
            c->request.client = b;
            // Full: the connection that has been slowest to send its request makes room. Those being answered stay.
            size_t count = 0; Connection * slow = nullptr;
            for (auto & o : open) if (!o->dead && !o->local) { count++; if (o->state != Connection::ANSWER && (!slow || o->since < slow->since)) slow = o.get(); }
            if (count >= limits.connections) { if (!slow) continue; slow->dead = true; }
        }
        open.push_back(std::move(c));
    }
}

void HttpServer::refuse(Connection & c, int status, const char * code, const std::string & why) {
    c.state = Connection::ANSWER; c.reply->send(status, "application/json", error_body("invalid_request_error", code, why));
}

static std::string trimmed(const std::string & s) {
    const size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// The request line and the headers. Anything unusual is refused rather than guessed at.
static bool parse_head(const std::string & head, HttpRequest & r, int & status, std::string & why) {
    status = 400; why = "The request is not valid HTTP.";
    size_t at = head.find("\r\n"); const std::string first = head.substr(0, at);
    const size_t a = first.find(' '), b = a == std::string::npos ? a : first.find(' ', a + 1);
    if (b == std::string::npos || first.find(' ', b + 1) != std::string::npos) return false;
    r.method = first.substr(0, a); std::string target = first.substr(a + 1, b - a - 1); const std::string version = first.substr(b + 1);
    if (r.method.empty() || r.method.size() > 16 || r.method.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ") != std::string::npos) return false;
    if (version != "HTTP/1.1" && version != "HTTP/1.0") { status = 505; why = "Only HTTP/1.1 is supported."; return false; }
    for (unsigned char c : target) if (c <= 32 || c >= 127) return false;
    if (target.empty() || target[0] != '/') return false;
    r.path = target.substr(0, target.find('?'));
    int count = 0;
    for (at += 2; at < head.size();) {
        const size_t end = head.find("\r\n", at); const std::string line = head.substr(at, end - at); at = end + 2;
        const size_t colon = line.find(':');
        if (colon == std::string::npos || colon == 0 || ++count > 100) return false;
        std::string name = line.substr(0, colon); const std::string value = trimmed(line.substr(colon + 1));
        for (char & c : name) { if (!isalnum((unsigned char) c) && !strchr("!#$%&'*+-.^_`|~", c)) return false; c = (char) tolower((unsigned char) c); }
        for (unsigned char c : value) if ((c < 32 && c != '\t') || c == 127) return false;
        const auto i = r.headers.find(name);
        if (i == r.headers.end()) r.headers[name] = value;
        else if (name == "host" || name == "content-length" || name == "authorization" || name == "content-type" || name == "transfer-encoding") return false;
        else i->second += ", " + value;
    }
    return true;
}

void HttpServer::parse(Connection & c) {
    if (c.local) {
        const size_t e = c.in.find('\n');
        if (e == std::string::npos) { if (c.in.size() > 200) c.dead = true; return; }
        const std::string a = local_answer(c.in.substr(0, e)); c.in.clear(); c.state = Connection::ANSWER;
        { const std::lock_guard<std::mutex> hold(c.reply->lock); c.reply->out = a; c.reply->finished = true; }
        return;
    }
    if (c.state == Connection::HEAD) {
        const size_t e = c.in.find("\r\n\r\n");
        if (e == std::string::npos || e > MOST_HEAD) { if (c.in.size() > MOST_HEAD) refuse(c, 431, "headers_too_large", "The headers are too large."); return; }
        int status; std::string why;
        if (!parse_head(c.in.substr(0, e + 2), c.request, status, why)) return refuse(c, status, "bad_request", why);
        if (c.request.headers.count("transfer-encoding")) return refuse(c, 411, "length_required", "Send the request with a Content-Length.");
        const std::string n = c.request.header("content-length");
        if (n.size() > 12 || n.find_first_not_of("0123456789") != std::string::npos) return refuse(c, 400, "bad_request", "The Content-Length is not valid.");
        c.body_size = n.empty() ? 0 : std::stoull(n); c.body_at = e + 4; c.state = Connection::ANSWER;
        if (!on_head(c.request, c.reply)) return;
        if (c.body_size > limits.body) return refuse(c, 413, "request_too_large", "The request is larger than " + std::to_string(limits.body >> 20) + " MB.");
        size_t all = c.body_size;
        for (const auto & o : open) if (o.get() != &c && o->state == Connection::BODY) all += o->body_size;
        if (all > limits.bodies) return refuse(c, 503, "overloaded", "Too many large requests at once. Try again shortly.");
        c.state = Connection::BODY;
        if (c.request.header("expect") == "100-continue") c.going = "HTTP/1.1 100 Continue\r\n\r\n";
    }
    if (c.state == Connection::BODY && c.in.size() - c.body_at >= c.body_size) {
        c.request.body = c.in.substr(c.body_at, c.body_size); std::string().swap(c.in); c.state = Connection::ANSWER;
        on_request(std::move(c.request), c.reply);
    }
}

void HttpServer::read_some(Connection & c) {
    char b[65536];
    for (int round = 0; round < 16; round++) {
        const ssize_t n = recv(c.fd, b, sizeof b, 0);
        if (n < 0) { if (errno != EAGAIN && errno != EINTR) c.dead = true; return; }
        if (n == 0) { c.dead = true; return; } // a client that has left cannot get an answer
        if (c.state == Connection::HEAD || c.state == Connection::BODY) { c.in.append(b, (size_t) n); parse(c); }
        // after the request nothing is expected; what still comes is thrown away
        if (n < (ssize_t) sizeof b) return;
    }
}

void HttpServer::write_some(Connection & c) {
    for (;;) {
        if (c.sent == c.going.size()) {
            c.going.clear(); c.sent = 0;
            const std::lock_guard<std::mutex> hold(c.reply->lock);
            c.going.swap(c.reply->out);
            if (c.going.empty()) {
                if (c.state == Connection::ANSWER && c.reply->finished) {
                    // Close only once the client has seen the end, or unread bytes from it would destroy the answer.
                    c.state = Connection::LINGER; shutdown(c.fd, SHUT_WR); c.linger_end = Clock::now() + std::chrono::seconds(2);
                }
                return;
            }
        }
        const ssize_t n = ::send(c.fd, c.going.data() + c.sent, c.going.size() - c.sent, MSG_NOSIGNAL);
        if (n < 0) { if (errno != EAGAIN && errno != EINTR) c.dead = true; return; }
        c.sent += (size_t) n; c.moved = Clock::now();
    }
}

void HttpServer::run() {
    auto tick = Clock::now(), end = Clock::time_point::max(); std::vector<pollfd> p;
    for (;;) {
        if (stopping && end == Clock::time_point::max()) {
            end = Clock::now() + std::chrono::seconds(5);
            for (int * fd : { &port_fd }) if (*fd >= 0) { close(*fd); *fd = -1; }
        }
        if (stopping && (open.empty() || Clock::now() > end)) return;
        p.clear(); p.push_back({ event_fd, POLLIN, 0 }); p.push_back({ port_fd, POLLIN, 0 }); p.push_back({ local_fd, POLLIN, 0 });
        for (const auto & c : open) p.push_back({ c->fd, (short) (POLLIN | (c->sent < c->going.size() ? POLLOUT : 0)), 0 });
        poll(p.data(), p.size(), 250);
        uint64_t x; while (read(event_fd, &x, sizeof x) > 0) {}
        const size_t known = open.size();
        for (size_t i = 0; i < known; i++) {
            Connection & c = *open[i]; const short r = p[i + 3].revents;
            if (r & (POLLERR | POLLNVAL)) c.dead = true;
            if (!c.dead && (r & (POLLIN | POLLHUP))) read_some(c);
            if (!c.dead) write_some(c);
        }
        if (port_fd >= 0 && (p[1].revents & POLLIN)) accept_all(port_fd, false);
        if (local_fd >= 0 && (p[2].revents & POLLIN)) accept_all(local_fd, true);
        const auto now = Clock::now();
        for (const auto & o : open) {
            Connection & c = *o; if (c.dead) continue;
            const auto age = now - c.since;
            if ((c.state == Connection::HEAD || c.state == Connection::BODY) && age > std::chrono::seconds(limits.request_seconds)) { if (c.local) c.dead = true; else refuse(c, 408, "request_timeout", "The request took too long to arrive."); }
            if (c.state == Connection::LINGER && now > c.linger_end) c.dead = true;
            if (c.sent == c.going.size()) c.moved = now; // nothing is waiting for the client
            else if (now - c.moved > std::chrono::seconds(limits.stall_seconds)) c.dead = true;
            if (c.reply->gone) c.dead = true;
        }
        open.erase(std::remove_if(open.begin(), open.end(), [](const auto & c) { return c->dead; }), open.end());
        if (now - tick >= std::chrono::seconds(1)) { tick = now; if (on_tick) on_tick(); }
    }
}

} // namespace hexed
