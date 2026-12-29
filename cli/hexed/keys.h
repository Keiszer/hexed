// The terminal while hexed asks something: single keys, nothing echoed. Restored at the end.
#pragma once
#include <cerrno>
#include <functional>
#include <poll.h>
#include <string>
#include <termios.h>
#include <unistd.h>
#include <vector>

namespace hexed {

class Keys {
  public:
    Keys() { if (!isatty(0) || !isatty(1) || tcgetattr(0, &was)) return; termios raw = was; cfmakeraw(&raw); raw.c_oflag |= OPOST | ONLCR; good = tcsetattr(0, TCSAFLUSH, &raw) == 0; } // FLUSH: what was typed before is no answer
    ~Keys() { if (good) tcsetattr(0, TCSAFLUSH, &was); }
    Keys(const Keys &) = delete; Keys & operator=(const Keys &) = delete;
    bool ok() const { return good; }
    // The keys pressed since the last call: "up", "down", "enter", "esc", "space", or the sign itself. {} after a tenth of a second without any.
    // {"end"}: the terminal is gone, or over() says that nobody waits any more.
    std::vector<std::string> next(const std::function<bool()> & over) {
        if (over && over()) return { "end" };
        pollfd p = { 0, POLLIN, 0 }; if (poll(&p, 1, 100) <= 0) return {};
        char b[64]; const ssize_t n = read(0, b, sizeof b); if (n < 0 && (errno == EINTR || errno == EAGAIN)) return {}; if (n <= 0) return { "end" };
        std::vector<std::string> o; for (ssize_t i = 0; i < n; i++) {
            if (b[i] == '\x1b' && i + 2 < n && (b[i + 1] == '[' || b[i + 1] == 'O')) {
                ssize_t e = i + 2; while (e < n && !(b[e] >= '@' && b[e] <= '~')) e++;
                if (e < n && e == i + 2 && (b[e] == 'A' || b[e] == 'B')) o.push_back(b[e] == 'A' ? "up" : "down");
                i = e; // other keys of this kind mean nothing here
            } else o.push_back(b[i] == '\x1b' ? "esc" : b[i] == '\r' || b[i] == '\n' ? "enter" : b[i] == ' ' ? "space" : b[i] == '\t' ? "down" : std::string(1, b[i]));
        }
        return o;
    }
    static void say(const std::string & s) { for (size_t i = 0; i < s.size();) { const ssize_t n = write(1, s.data() + i, s.size() - i); if (n <= 0 && errno != EINTR) break; if (n > 0) i += (size_t) n; } }
  private:
    termios was; bool good = false;
};

} // namespace hexed
