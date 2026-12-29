/* map_try LIB MB...: opens the engine's library on the NPU, runs nothing in it, and maps areas of these sizes in this order, as sc3_quasar_dev_main.c does; an area that is refused is reported and left out. A leading "+": afterwards the largest further area, in steps of 16 MB.
 * What for: a program on the 8 Elite's NPU reaches 4 GB, but not every set of areas that adds up to less fits. The kernel writes "failed to map buffer" for every refusal. gcc -O2 -I$SDK/incs -I$SDK/incs/stddef map_try.c -l:libcdsprpc.so */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "remote.h"
#include "rpcmem.h"
#include "AEEStdErr.h"
#ifndef CDSP_DOMAIN_ID
#define CDSP_DOMAIN_ID 3
#endif
static void *b[64]; static uint64_t z[64]; static int fd[64], n;
static int add(uint64_t bytes) { void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, bytes); if (!p) return -1; const int f = rpcmem_to_fd(p);
    if (fastrpc_mmap(CDSP_DOMAIN_ID, f, p, 0, bytes, FASTRPC_MAP_FD_DELAYED)) { rpcmem_free(p); return 1; } b[n] = p; z[n] = bytes; fd[n++] = f; return 0; }
int main(int ac, char **av) {
    if (ac < 3 || ac > 40) return 2;
    char p[4096], uri[4400]; if (!realpath(av[1], p)) return 2; int probe = av[2][0] == '+', bad = 0; double sum = 0;
    struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    rpcmem_init(); snprintf(uri, sizeof uri, "file:///%s?engine_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp", p); remote_handle64 h = 0; int e = remote_handle64_open(uri, &h); if (e) { printf("open rc=%d\n", e); return 1; }
    struct remote_rpc_control_latency lat = { .enable = 1 }; (void)remote_handle64_control(h, DSPRPC_CONTROL_LATENCY, &lat, sizeof lat); /* as the engine does */
    for (int i = 2 + probe; i < ac; i++) { const double mb = atof(av[i]); const uint64_t by = ((uint64_t)(mb * 1e6) + 4095u) & ~4095ull; const int r = add(by); if (r) { printf(" [%.1f %s]", mb, r < 0 ? "no memory" : "REFUSED"); bad++; if (r < 0) break; } else { printf(" %.1f", mb); sum += mb; } }
    printf(" | mapped %.0f MB, refused %d", sum, bad); if (probe) { uint64_t s = 1024ull << 20; for (; s; s -= 16ull << 20) if (!add(s)) break; printf(", one more of %.0f MB fits", (double)s / 1e6); } puts("");
    while (n--) { fastrpc_munmap(CDSP_DOMAIN_ID, fd[n], b[n], z[n]); rpcmem_free(b[n]); } remote_handle64_close(h); return 0; }
