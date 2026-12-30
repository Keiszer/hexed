#include "engine_ask.h"
#include <chrono>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <vector>
#include <unistd.h>
extern char ** environ;
namespace hexed {

std::string engine_program() {
    const char * own = getenv("HEXED_ENGINE"); if (own && *own) return own;
    char self[PATH_MAX]; const ssize_t n = readlink("/proc/self/exe", self, sizeof self); const std::string p(self, n > 0 ? (size_t) n : 0);
    return p.substr(0, p.rfind('/') + 1) + "hexed-engine";
}

void ask_engine(model_info & m, const std::string & path, long long context, long long batch, const std::string & experts) {
    if (m.run == MI_QWEN4) return;
    const auto no = [&](const std::string & why) { m.run = MI_NONE; snprintf(m.why, sizeof m.why, "%s", why.c_str()); };
    const std::string program = engine_program(); if (access(program.c_str(), X_OK)) { no("this build has no engine program (hexed-engine is missing)"); return; }
    const std::string file = path[0] == '-' ? "./" + path : path; std::vector<std::string> a = { program, "--model", file, "--ctx-size", std::to_string(context), "--ubatch-size", std::to_string(batch), "--check" };
    if (m.experts) { a.push_back("--expert-ram"); a.push_back(experts); } // as it is started later: with some of them on the SSD more models run
    std::vector<char *> argv; for (auto & x : a) argv.push_back(&x[0]);
    argv.push_back(nullptr);
    int p[2]; if (pipe2(p, O_CLOEXEC)) { no("the engine could not be asked"); return; }
    posix_spawn_file_actions_t f; posix_spawn_file_actions_init(&f); posix_spawn_file_actions_addopen(&f, 0, "/dev/null", O_RDONLY, 0); posix_spawn_file_actions_adddup2(&f, p[1], 1); posix_spawn_file_actions_addopen(&f, 2, "/dev/null", O_WRONLY, 0);
    pid_t pid = -1; const int rc = posix_spawn(&pid, program.c_str(), &f, nullptr, argv.data(), environ); posix_spawn_file_actions_destroy(&f); close(p[1]);
    std::string t; bool late = false; const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(30); char b[2048];
    while (!rc) {
        const long long left = std::chrono::duration_cast<std::chrono::milliseconds>(end - std::chrono::steady_clock::now()).count(); pollfd q = { p[0], POLLIN, 0 };
        if (left <= 0 || poll(&q, 1, (int) left) == 0) { late = true; kill(pid, SIGKILL); break; }
        const ssize_t n = read(p[0], b, sizeof b); if (n <= 0) break;
        if (t.size() < 4096) t.append(b, (size_t) n);
    }
    close(p[0]); int st = -1; if (!rc) while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    while (!t.empty() && t.back() == '\n') t.pop_back();
    if (!rc && !late && WIFEXITED(st) && !WEXITSTATUS(st) && t == "runs") { m.run = MI_STEPS; m.why[0] = 0; return; }
    no(t.compare(0, 4, "NO: ") ? late ? "the engine did not answer the question whether it can run this model" : "the engine failed at the question whether it can run this model" : t.substr(4));
}

} // namespace hexed
