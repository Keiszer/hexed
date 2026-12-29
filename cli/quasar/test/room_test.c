/* room_test.c: which way he_room.h makes room, with made-up control groups in a folder. gcc -O2 -pthread -o t cli/quasar/test/room_test.c && ./t FOLDER. -DFAULT=1: only the usual place is looked at, as before
 * 2026-12-27: must FAIL; room.sh plants more. The helper takes 48 MB for a moment */
#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
static char dir[200], usual[240], host[240], swaps[240], waits[240];
#ifndef FAULT
#define FAULT 0
#endif
#if FAULT == 1
#define HR_ROOTS usual
#else
#define HR_ROOTS usual, host
#endif
#define HR_SWAPS swaps
#define HR_WAITS waits
#define HR_ASK 3.0
#define HR_ASK_SOFT 1.0
#include <stdint.h>
static uint64_t have, gain, own, anon, pages; /* own: these three lines are what they say */ static int hr_askers(void); static char seen[400];
static uint64_t mem_line(const char *what) { /* every request that arrived brings `gain`; one is 19 characters long, or 18 when several threads ask */
    if (own) return !strcmp(what, "MemAvailable:") ? own : !strcmp(what, "AnonPages:") ? anon : !strcmp(what, "MemFree:") ? pages : 0u;
    struct stat s; return have + (seen[0] && !stat(seen, &s) ? (uint64_t)s.st_size / (hr_askers() > 1 ? 18u : 19u) * gain : 0u); }
#include "../he_room.h"
static int bad, n; static void ok(int x, const char *w) { n++; if (!x) { bad++; printf("FAIL %s\n", w); } }
static void tree(const char *root, const char *part) { /* mkdir -p, then an empty file that keeps what is written */
    char p[400], c[400]; snprintf(p, sizeof p, "%s/sys/fs/cgroup/user.slice/user-%u.slice/user@%u.service/%smemory.reclaim", root, getuid(), getuid(), part);
    for (char *s = p + 1; (s = strchr(s, '/')); s++) { snprintf(c, sizeof c, "%.*s", (int)(s - p), p); mkdir(c, 0700); } FILE *f = fopen(p, "w"); if (f) fclose(f); snprintf(seen, sizeof seen, "%s", p); }
static long size(void) { struct stat s; return stat(seen, &s) ? -1 : (long)s.st_size; }
static void swap(unsigned long long kb) { FILE *f = fopen(swaps, "w"); if (f) { fprintf(f, "Filename Type Size Used Priority\n/dev/zram0 partition %llu 0 100\n", kb); fclose(f); } }
static void wait_us(unsigned long long us) { FILE *f = fopen(waits, "w"); if (f) { fprintf(f, "some avg10=0.00 avg60=0.00 avg300=0.00 total=99999999\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=%llu\n", us); fclose(f); } }
static void *later(void *a) { usleep(400000); wait_us(1000 + (unsigned long long)(uintptr_t)a); return NULL; }
/* seconds that a program which never refuses, and gives nothing, is asked */
static double asked(int soft) { char a[400]; tree(usual, "app.slice/"); snprintf(a, sizeof a, "%s", seen); (void)unlink(a); if (symlink("/dev/null", a)) bad++; const double t0 = hr_now(); if (soft) hr_try(own * 2u); else hr_ask(own * 2u, 0); (void)unlink(a); return hr_now() - t0; }
/* way and seconds; the programs wait for so many us from 0.4 s on */
static int run(int soft, uint64_t need, unsigned us, double *s) { pthread_t t; wait_us(1000); pthread_create(&t, NULL, later, (void *)(uintptr_t)us); hr_way = 0; const double t0 = hr_now(); if (soft) hr_try(need); else hr_make(need, need); *s = hr_now() - t0; pthread_join(t, NULL); return hr_way; }
int main(int c, char **v) {
    if (c < 2) return 2; snprintf(dir, sizeof dir, "%s", v[1]); mkdir(dir, 0700); snprintf(usual, sizeof usual, "%s/u", dir); snprintf(host, sizeof host, "%s/h", dir); snprintf(swaps, sizeof swaps, "%s/swaps", dir); snprintf(waits, sizeof waits, "%s/waits", dir); (void)remove(waits); mkdir(usual, 0700); mkdir(host, 0700);
    unsetenv("QUASAR_GEN_TEST_FREE"); setenv("QUASAR_ROOM_ASKERS", "1", 1); have = 1000; gain = 100; swap(4000000);
    hr_way = 0; hr_ask(1300, 0); ok(!hr_way, "no control groups at all: nothing done");
    { const uint64_t M = 1000000ull; double s; own = 1000 * M; anon = 4000 * M; pages = 0; hr_way = 0; hr_try(1100 * M); ok(!hr_way, "waiting is not counted here: not pressed");
        anon = 500 * M; ok(run(1, 3000 * M, 0, &s) == 0 && s < 1, "what is idle would not do: not pressed");
        anon = 4000 * M; ok(run(1, 1100 * M, 300000, &s) == 6 && s > .3 && s < 2.4 && strstr(hr_how(), "had to wait"), "pressed until programs have to wait");
        ok(run(1, 1100 * M, 50000, &s) == 2 && s > 2.9, "a short wait does not count"); ok(run(0, 1100 * M, 300000, &s) == 2 && s > 2.9, "what must be is pressed for as before");
        pages = 100000 * M; ok(run(1, 1040 * M, 0, &s) == 2 && s < 2.4, "nobody waits: pressed to the end"); own = 0; (void)remove(waits); }
    tree(host, "app.slice/"); hr_way = 0; hr_make(1300, 1300); ok(hr_way == 1 && size() == 57 && !strcmp(hr_how(), "asked for, gently"), "only the host's, as in a container: asked there, just as often as needed, no helper");
    tree(host, "app.slice/"); swap(100000); hr_way = 0; hr_make(1300, 1000); ok(!hr_way && mem_line("MemAvailable:") == 1000, "the reserve cannot be had, but what must be is there: no helper");
    hr_way = 0; hr_make(1300, 1001); ok(hr_way == 2 && mem_line("MemAvailable:") == 1000, "what must be is not there: the helper"); swap(4000000);
    tree(host, "app.slice/"); swap(100000); hr_way = 0; hr_ask(1300, 0); ok(!hr_way && size() == 0, "swap nearly full: not asked"); swap(4000000);
    tree(usual, ""); hr_way = 0; hr_ask(1300, 0); ok(hr_way == 1 && size() == 57, "the usual place, without app.slice");
    tree(usual, "app.slice/"); hr_way = 0; hr_ask(1000, 0); ok(!hr_way && size() == 0, "room enough: not asked");
    unsetenv("QUASAR_ROOM_ASKERS"); ok(hr_askers() == 4, "four threads by default"); setenv("QUASAR_ROOM_ASKERS", "9", 1); ok(hr_askers() == 4, "a number that makes no sense: the default"); unsetenv("QUASAR_ROOM_ASKERS");
    tree(usual, "app.slice/"); hr_way = 0; hr_ask(3000, 0); ok(hr_way == 1 && size() >= 20 * 18 && size() <= 23 * 18 && size() % 18 == 0, "four threads: every request arrives whole, at most three more than needed");
    { char a[400]; tree(usual, "app.slice/"); snprintf(a, sizeof a, "%s", seen); unlink(a); ok(!symlink("/dev/full", a), "a group that refuses"); tree(usual, ""); hr_way = 0; hr_ask(3000, 0); ok(hr_way == 1 && size() >= 20 * 18, "the applications have nothing left: the whole user is asked"); }
    own = 1000000000ull; anon = 0; { const double s = asked(1), h = asked(0); ok(s > .9 && s < 1.6, "with another way out: asked for the shorter time"); ok(h > 2.9 && h < 3.6, "what must be is asked for as long as before"); } own = 0;
    printf("%s, %d of %d\n", bad ? "FAIL" : "PASS", n - bad, n); return bad != 0; }
