// A small HTTP/1.1 server for a few clients. One thread watches all connections and never waits for any of them.
// Every connection carries one request and is closed after its answer.
#pragma once
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace hexed {

struct HttpRequest {
    std::string method, path, body, client;
    std::map<std::string, std::string> headers; // names in small letters
    std::string header(const std::string & name) const { const auto i = headers.find(name); return i == headers.end() ? "" : i->second; }
};

// The answer to one request. Any thread may use it; nothing here ever waits.
class HttpReply {
  public:
    void send(int status, const std::string & type, const std::string & body, const std::string & more_headers = "");
    // An answer of unknown length: begin once, then write, then end.
    void begin(int status, const std::string & type);
    void write(const std::string & bytes);
    void end();
    bool begun() const { return started; }
    bool closed() const { return gone; } // the client left, or stopped reading
  private:
    friend class HttpServer;
    std::mutex lock;
    std::string out;
    bool finished = false;
    std::atomic<bool> started{ false }, gone{ false };
    std::function<void()> wake;
};
using Reply = std::shared_ptr<HttpReply>;

class HttpServer {
  public:
    struct Limits { size_t connections = 32, body = 8u << 20, bodies = 64u << 20; int request_seconds = 30, stall_seconds = 60; };

    // Called as soon as the headers are there, before the body is read. true: go on; false: it has answered.
    std::function<bool(const HttpRequest &, const Reply &)> on_head;
    // Called with the whole request, on the watching thread: it must not wait.
    std::function<void(HttpRequest, const Reply &)> on_request;
    // Called about once a second.
    std::function<void()> on_tick;

    HttpServer(const Limits & l);
    ~HttpServer();
    HttpServer(const HttpServer &) = delete;
    // Binds to a numeric address. port 0: any free one. Throws Refusal. Returns the port.
    int listen(const std::string & host, int port);
    // A local socket whose clients send one line and get one text back.
    void listen_local(const std::string & path, std::function<std::string(const std::string &)> answer);
    // Until stop(); then open answers have some time to finish.
    void run();
    void stop();
    void wake();

  private:
    struct Connection;
    Limits limits;
    int port_fd = -1, local_fd = -1, event_fd = -1;
    std::function<std::string(const std::string &)> local_answer;
    std::vector<std::unique_ptr<Connection>> open;
    std::atomic<bool> stopping{ false };
    void accept_all(int fd, bool local);
    void read_some(Connection & c);
    void parse(Connection & c);
    void write_some(Connection & c);
    void refuse(Connection & c, int status, const char * code, const std::string & why);
};

std::string error_body(const std::string & type, const std::string & code, const std::string & message);
const char * status_text(int status);

} // namespace hexed
