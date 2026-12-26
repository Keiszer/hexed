#ifndef SSD_AWAKE_H
#define SSD_AWAKE_H
/* Client of ssd_awaked: the SSD stays awake while a request runs and for `keep` seconds after the last one, then may sleep again although the
 * model stays loaded. keep: seconds, SSD_ALWAYS (until ssd_end) or SSD_OFF (never touched). Without the helper installed nothing happens. */
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#define SSD_ALWAYS (-1.0)
#define SSD_OFF    (-2.0)
static struct { pthread_mutex_t m; pthread_cond_t c; pthread_t t; int fd, busy, up, end; double keep; struct timespec at; } ssd = { .m = PTHREAD_MUTEX_INITIALIZER, .fd = -1, .keep = SSD_OFF };
static const char *ssd_path = "/run/ssd-awake.sock";
static void *ssd_timer(void *u) { (void)u; pthread_mutex_lock(&ssd.m);
    while (!ssd.end) { if (ssd.fd < 0 || ssd.busy || ssd.keep < 0) { pthread_cond_wait(&ssd.c, &ssd.m); continue; } const struct timespec at = ssd.at; if (pthread_cond_timedwait(&ssd.c, &ssd.m, &at) == ETIMEDOUT && ssd.fd >= 0 && !ssd.busy && !memcmp(&at, &ssd.at, sizeof at)) { close(ssd.fd); ssd.fd = -1; } }
    pthread_mutex_unlock(&ssd.m); return NULL; }
static void ssd_begin(double keep) { pthread_condattr_t a; ssd.keep = keep;
    if (keep == SSD_OFF) return;
    pthread_condattr_init(&a); pthread_condattr_setclock(&a, CLOCK_MONOTONIC); pthread_cond_init(&ssd.c, &a); ssd.up = !pthread_create(&ssd.t, NULL, ssd_timer, NULL); if (!ssd.up) ssd.keep = SSD_OFF; }
static int ssd_busy(void) { /* a request starts: 1 awake, 0 not (no helper, or it cannot) */
    if (ssd.keep == SSD_OFF) return 0;
    pthread_mutex_lock(&ssd.m); ssd.busy = 1; char r = 'A';
    if (ssd.fd < 0) { struct sockaddr_un s = { .sun_family = AF_UNIX }; strncpy(s.sun_path, ssd_path, sizeof s.sun_path - 1); const int f = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0); struct pollfd p = { .fd = f, .events = POLLIN }; r = 0;
        if (f >= 0 && !connect(f, (struct sockaddr *)&s, sizeof s) && poll(&p, 1, 1000) == 1 && read(f, &r, 1) == 1 && r == 'A') ssd.fd = f; else if (f >= 0) close(f); }
    pthread_mutex_unlock(&ssd.m); return r == 'A'; }
static void ssd_idle(void) {
    if (ssd.keep == SSD_OFF) return;
    pthread_mutex_lock(&ssd.m); ssd.busy = 0; clock_gettime(CLOCK_MONOTONIC, &ssd.at); if (ssd.keep > 0) { const double t = (double)ssd.at.tv_nsec * 1e-9 + ssd.keep; ssd.at.tv_sec += (time_t)t; ssd.at.tv_nsec = (long)((t - (double)(time_t)t) * 1e9); } pthread_cond_signal(&ssd.c); pthread_mutex_unlock(&ssd.m); }
static void ssd_end(void) {
    if (!ssd.up) return;
    pthread_mutex_lock(&ssd.m); ssd.end = 1; pthread_cond_signal(&ssd.c); pthread_mutex_unlock(&ssd.m); pthread_join(ssd.t, NULL); if (ssd.fd >= 0) close(ssd.fd); ssd.fd = -1; ssd.up = 0; }
#endif
