/* ssd_awaked - keeps the SSD out of its sleep states while any client holds a connection; run by systemd as root (see install.sh).
 *   ssd_awaked DIR STATE            serve the socket systemd passes in; leaves after 30 s without clients (systemd starts it again when needed)
 *   ssd_awaked --restore DIR STATE  put the saved settings back if a crash left them changed
 * DIR is the controller, /sys/class/nvme/nvme0. A client that exits or crashes loses its connection, so the old settings always come back.
 * Nothing a client sends is read. Switching off the link's L1 state also switches off its substates, and switching it on again does not bring
 * them back: every switch is saved and restored by itself. */
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
enum { N = 6, MAXC = 16 };
static const char *const sw[N] = { "device/link/l1_aspm", "device/link/l1_1_aspm", "device/link/l1_2_aspm", "device/link/l1_1_pcipm", "device/link/l1_2_pcipm", "power/pm_qos_latency_tolerance_us" }; /* l1_aspm first */
static const char *dir, *state; static volatile sig_atomic_t quit; static void on_term(int s) { (void)s; quit = 1; }
static int get(int i, char v[32]) { char p[512]; snprintf(p, sizeof p, "%s/%s", dir, sw[i]); FILE *f = fopen(p, "r"); v[0] = 0; if (!f) return -1; const int ok = fgets(v, 32, f) != NULL; fclose(f); v[strcspn(v, "\n")] = 0; return ok && v[0] ? 0 : -1; }
static int put(int i, const char *v) { char p[512]; snprintf(p, sizeof p, "%s/%s", dir, sw[i]); const int f = open(p, O_WRONLY | O_TRUNC | O_CLOEXEC); if (f < 0) return -1; const ssize_t n = (ssize_t)strlen(v), k = write(f, v, (size_t)n); return close(f) || k != n ? -1 : 0; }
static int restore(void) {
    FILE *f = fopen(state, "r"); if (!f) return 0; int i, bad = 0; char v[32]; while (fscanf(f, "%d %31s", &i, v) == 2) if (i >= 0 && i < N && put(i, v)) { fprintf(stderr, "cannot restore %s to %s\n", sw[i], v); bad = 1; }
    fclose(f); if (!bad) unlink(state); fprintf(stderr, "SSD sleep settings restored%s\n", bad ? " in part" : ""); return bad;
}
static int awake(void) { /* saved before anything is changed; an existing file is from a crash and holds the true settings */
    char v[N][32]; int has[N], n = 0; if (access(state, F_OK) == 0) restore();
    for (int i = 0; i < N; i++) { has[i] = !get(i, v[i]); if (has[i] && i == N - 1 && strspn(v[i], "0123456789") != strlen(v[i])) has[i] = 0; n += has[i]; } if (!n) return -1;
    FILE *f = fopen(state, "wx"); if (!f) return -1; for (int i = 0; i < N; i++) if (has[i]) fprintf(f, "%d %s\n", i, v[i]);
    if (fflush(f) || fsync(fileno(f))) { fclose(f); unlink(state); return -1; } fclose(f);
    int bad = 0; for (int i = 0; i < N; i++) if (has[i] && strcmp(v[i], "0")) bad |= put(i, "0") != 0; fprintf(stderr, "SSD kept awake%s\n", bad ? " in part" : ""); return bad;
}
int main(int ac, char **av) {
    if (ac == 4 && !strcmp(av[1], "--restore")) { dir = av[2]; state = av[3]; return restore(); }
    if (ac != 3) { fprintf(stderr, "usage: ssd_awaked [--restore] DIR STATE\n"); return 2; } dir = av[1]; state = av[2];
    const char *lf = getenv("LISTEN_FDS"); if (!lf || atoi(lf) != 1) { fprintf(stderr, "no socket from systemd\n"); return 2; }
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = on_term; sigaction(SIGTERM, &sa, NULL); sigaction(SIGINT, &sa, NULL); signal(SIGPIPE, SIG_IGN);
    struct pollfd p[1 + MAXC] = { { .fd = 3, .events = POLLIN } }; int n = 0, rc = 0, on = 0;
    while (!quit) { p[0].events = n < MAXC ? POLLIN : 0; const int k = poll(p, (nfds_t)(1 + n), n ? -1 : 30000); if (k < 0) { if (errno == EINTR) continue; rc = 1; break; } if (!k) break;
        for (int i = n; i >= 1; i--) if (p[i].revents) { char b[64]; const ssize_t g = recv(p[i].fd, b, sizeof b, MSG_DONTWAIT); if (g > 0 || (g < 0 && (errno == EAGAIN || errno == EINTR))) continue; close(p[i].fd); p[i] = p[n--]; }
        if (p[0].revents & POLLIN) { const int c = accept(3, NULL, NULL); if (c >= 0) { if (!on) on = awake() < 0 ? 0 : 1; (void)!write(c, on ? "A" : "N", 1); p[++n] = (struct pollfd){ .fd = c, .events = POLLIN }; } }
        if (!n && on) { rc |= restore(); on = 0; } }
    if (on) rc |= restore();
    return rc;
}
