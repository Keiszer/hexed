/* he_start.h: a start that can be followed and slowed down. Part of quasar_gen.c. A precaution, not a cure: the laptop used for development has restarted without warning, sometimes a few seconds after the start of a
 * model, when everything happens at once: 2 GB/s from the SSD, all threads packing, 8 GB of memory taken within a second, the program on the NPU created and its memory mapped. Which of these it was, if any, is
 * not known. So every one has a switch of its own, all of them off, and QUASAR_START_TRACE tells what was about to happen. Option, variable, what it does:
 *   --start-trace F   QUASAR_START_TRACE  a line in F before every step, on the disk before the step begins; all processes write into the same file
 *   --start-pause S   QUASAR_START_PAUSE  S seconds in every session between the end of reading and packing and the first call that creates or maps anything on the NPU
 *   --start-rest S    QUASAR_START_REST   S seconds after a session has started, before the next one begins to read
 *   --load-rate MB    QUASAR_LOAD_RATE    at most so many MB of the model's file a second
 *   --touch-rate MB   QUASAR_TOUCH_RATE   at most so many MB a second of new memory, area by area, zeros in steps of 32 MB
 *   --load-threads N                      fewer threads that pack (as before) */
#ifndef HE_START_H
#define HE_START_H
#include <linux/magic.h>
#include <sys/statfs.h>
static struct { int fd; double t0, pause, rest, read, touch, due; } hg = { .fd = -1 };
static double hg_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
/* before a step. The line is on the disk when this returns: whatever comes after it stopped the machine, or nothing did */
static void hg_step(const char *what, int k, uint64_t bytes) {
    if (hg.fd < 0) return;
    char l[300]; struct timespec w; clock_gettime(CLOCK_REALTIME, &w); struct tm d; localtime_r(&w.tv_sec, &d);
    int n = snprintf(l, sizeof l, "%02d:%02d:%02d.%03ld %8.3f s pid %d part %d: %s", d.tm_hour, d.tm_min, d.tm_sec, w.tv_nsec / 1000000, hg_now() - hg.t0, (int)getpid(), g_me + 1, what);
    if (k >= 0) n += snprintf(l + n, sizeof l - (size_t)n, " %d", k);
    if (bytes) n += snprintf(l + n, sizeof l - (size_t)n, ", %.1f MB", (double)bytes / 1e6);
    l[n++] = '\n'; if (write(hg.fd, l, (size_t)n) != n || fdatasync(hg.fd)) { close(hg.fd); hg.fd = -1; fprintf(stderr, "[the start's trace cannot be written: it ends here]\n"); }
}
/* 0; 1: the program is to stop */
static int hg_sleep(double s) { const double end = hg_now() + s; for (;;) { if (g_stop || (g_me && getppid() != g_parent)) return 1; const double d = end - hg_now(); if (d <= 0) return 0; usleep(d > .1 ? 100000u : (unsigned)(d * 1e6) + 1u); } }
static int hg_wait(const char *what, double s) { if (s <= 0) return 0; hg_step(what, (int)s, 0); return hg_sleep(s); }
static int hg_before_open(void) { return hg_wait("pause before the NPU, seconds:", hg.pause); }
/* n bytes at no more than `rate`: waits until what came before is paid for */
static void hg_pace(double rate, uint64_t n) { const double t = hg_now(); if (rate <= 0) return; if (hg.due < t) hg.due = t; hg.due += (double)n / rate; (void)hg_sleep(hg.due - t); }
static void hg_touch(uint8_t *p, uint64_t n, int zero) { /* a new area: the system has cleared it already when it was allocated, all at once; so the wait comes after it, and the zeros go in steps */
    if (!zero) { hg_pace(hg.touch, n); return; }
    for (uint64_t at = 0; at < n; at += 32u << 20) { const uint64_t z = n - at < (32u << 20) ? n - at : 32u << 20; memset(p + at, 0, z); hg_pace(hg.touch, z); } }
static void hg_read(uint64_t n) { hg_pace(hg.read, n); } /* other files than the model's */
static int hg_number(const char *name, double lo, double hi, double *to) { const char *e = getenv(name); if (!e || !*e) return 0; char *z; const double v = strtod(e, &z); if (*z || !(v >= lo && v <= hi)) return refuse("%s takes a number from %g to %g", name, lo, hi); *to = v; return 0; }
static int hg_begin(void) { /* after the options, before anything else */
    hg.t0 = hg_now(); if (hg_number("QUASAR_START_PAUSE", 0, 600, &hg.pause) || hg_number("QUASAR_START_REST", 0, 600, &hg.rest) || hg_number("QUASAR_LOAD_RATE", 0, 100000, &hg.read) || hg_number("QUASAR_TOUCH_RATE", 0, 100000, &hg.touch)) return 2;
    hg.read *= 1e6; hg.touch *= 1e6; const char *f = getenv("QUASAR_START_TRACE"); if (!f || !*f) return 0;
    struct statfs s; hg.fd = open(f, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644); if (hg.fd < 0 || fstatfs(hg.fd, &s)) return refuse("--start-trace: cannot write %s", f);
    if (s.f_type == TMPFS_MAGIC || s.f_type == RAMFS_MAGIC) { close(hg.fd); hg.fd = -1; return refuse("--start-trace: %s lies in memory and would be gone after a crash; take a file on the disk", f); }
    char d[PATH_MAX]; snprintf(d, sizeof d, "%s", f); char *cut = strrchr(d, '/'); if (cut) cut[cut == d] = 0; else strcpy(d, "."); const int q = open(d, O_RDONLY | O_DIRECTORY | O_CLOEXEC); if (q >= 0) { (void)!fsync(q); close(q); } /* the file's name, too */
    char l[200]; snprintf(l, sizeof l, "start; pause %g s, rest %g s, read %g MB/s, touch %g MB/s, packing threads (0: all)", hg.pause, hg.rest, hg.read / 1e6, hg.touch / 1e6); hg_step(l, g_threads, 0); return 0;
}
/* the first request of a session is a step, too */
static void hg_request(const char *what) { static int had; if (had) return; had = 1; hg_step(what, -1, 0); }
#endif
