/* npu_links.h: the connections to the NPU that the kernel hands out (fastrpc "compute-cb"), and whether one of them lacks memory protection. The kernel gives each new session the first free one.
 * Without an IOMMU group the DSP's accesses go nowhere defined: an AYN Odin 3 Portal stopped dead, without a message, four times of four when its fifth session got connection 12 (2026-12-26).
 * The driver does not let anyone take a connection away (suppress_bind_attrs), so the engine must do with those before it. There (sm8750.dtsi, Linux 7.2) the entries of connection 12 overlap one another and those of 14 the ones of 13, so the SMMU driver refuses both, and the fastrpc driver uses them all the same. */
#ifndef NPU_LINKS_H
#define NPU_LINKS_H
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define NL_MAX 32
struct nl_link { char dev[256]; int id, bound, safe; };
static int nl_cmp(const void *a, const void *b) { return ((const struct nl_link *)a)->id - ((const struct nl_link *)b)->id; }
static int nl_has(const char *root, const char *dev, const char *what) { char p[600], t[8]; snprintf(p, sizeof p, "%s/%s/%s", root, dev, what); return readlink(p, t, sizeof t) > 0; }
/* The first connection without protection that a session could get: its device, else NULL; *before: how many come before it. root: /sys/bus/platform/devices. A device without a single protected
 * connection has no such units: nothing to say. Only those that belong to the driver count. */
static const char *nl_unsafe(const char *root, int *before) {
    static struct nl_link l[2][NL_MAX]; static char bus[2][160]; int n[2] = { 0, 0 }; DIR *d = opendir(root); const struct dirent *e; if (!d) return NULL;
    while ((e = readdir(d))) { const char *c = strstr(e->d_name, ":compute-cb@"); if (!c || (size_t)(c - e->d_name) >= sizeof bus[0]) continue;
        const size_t k = (size_t)(c - e->d_name); int g = 0; while (g < 2 && *bus[g] && (strlen(bus[g]) != k || memcmp(bus[g], e->d_name, k))) g++;
        if (g == 2 || n[g] == NL_MAX) continue;
        memcpy(bus[g], e->d_name, k); bus[g][k] = 0; struct nl_link *const x = &l[g][n[g]++];
        memcpy(x->dev, e->d_name, strlen(e->d_name) + 1); x->id = atoi(c + 12); x->bound = nl_has(root, e->d_name, "driver"); x->safe = nl_has(root, e->d_name, "iommu_group"); }
    closedir(d); const char *bad = NULL; *before = NL_MAX;
    for (int g = 0; g < 2; g++) { int bound = 0, safe = 0; qsort(l[g], (size_t)n[g], sizeof l[g][0], nl_cmp); for (int i = 0; i < n[g]; i++) { bound += l[g][i].bound; safe += l[g][i].safe; }
        for (int i = 0; safe && !bad && i < bound; i++) if (l[g][i].bound && !l[g][i].safe) { bad = l[g][i].dev; *before = i; } }
    memset(bus, 0, sizeof bus); return bad;
}
#define NL_ROOT "/sys/bus/platform/devices"
/* How many connections to the compute DSP other programs hold. The files of other users' programs cannot be seen, so the known ones are counted by name: cdsprpcd (the listener) holds one, fsr4npud
 * (FSR 4 on the NPU, Armada) one for its session and two for its memory. proc: /proc. */
static int nl_taken(const char *proc) {
    DIR *d = opendir(proc), *f; const struct dirent *e; int n = 0; char p[400], t[300]; if (!d) return 0;
    while ((e = readdir(d))) { if (*e->d_name < '0' || *e->d_name > '9' || atoi(e->d_name) == (int)getpid()) continue;
        snprintf(p, sizeof p, "%s/%.20s/fd", proc, e->d_name); f = opendir(p); const struct dirent *x; int seen = f != NULL;
        while (f && (x = readdir(f))) { ssize_t k; snprintf(p, sizeof p, "%s/%.20s/fd/%.20s", proc, e->d_name, x->d_name); if ((k = readlink(p, t, sizeof t - 1)) > 0) { t[k] = 0; n += !strncmp(t, "/dev/fastrpc-cdsp", 17); } }
        if (f) closedir(f);
        if (!seen) { snprintf(p, sizeof p, "%s/%.20s/comm", proc, e->d_name); FILE *c = fopen(p, "r"); if (c) { if (fgets(t, sizeof t, c)) n += !strcmp(t, "cdsprpcd\n") ? 1 : !strcmp(t, "fsr4npud\n") ? 3 : 0; fclose(c); } } }
    closedir(d); return n;
}
#endif
