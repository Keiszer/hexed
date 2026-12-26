/* LD_PRELOAD library: runs the exact test program up to its first DSP call, compares the session header with the library's build settings, and exits. Never reaches the DSP. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/mman.h>
#include "sc3_session_layout.h"
static void *A[64]; static int n;
void rpcmem_init(void) {}
void *rpcmem_alloc(int h, uint32_t f, int s) { (void)h; (void)f; void *p = mmap(NULL, (size_t)(uint32_t)s, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (p == MAP_FAILED || n == 64) return NULL; return A[n++] = p; }
void rpcmem_free(void *p) { (void)p; }
int rpcmem_to_fd(void *p) { for (int i = 0; i < n; i++) if (A[i] == p) return 100 + i; return -1; }
int remote_session_control(uint32_t r, void *d, uint32_t l) { (void)r; (void)d; (void)l; return 0; }
int remote_handle64_control(uint64_t h, uint32_t r, void *d, uint32_t l) { (void)h; (void)r; (void)d; (void)l; return 0; }
int fastrpc_mmap(int d, int fd, void *a, int o, size_t l, int f) { (void)d; (void)fd; (void)a; (void)o; (void)l; (void)f; return 0; }
int remote_handle64_invoke(uint64_t h, uint32_t s, void *a) { (void)h; (void)s; (void)a; printf("HEADER_CHECK FAIL a call before the session was opened\n"); fflush(stdout); _exit(1); }
int remote_handle64_open(const char *u, uint64_t *out) { (void)u; (void)out; int bad = 1;
    for (int i = 0; i < n; i++) { const struct sc3_header *q = A[i]; if (q->magic != SC3_MAGIC_ARENA) continue; bad = 0;
#define C(f, v) do { if ((uint64_t)q->f != (uint64_t)(v)) { bad = 1; printf("header %s is %llu, the library expects %llu\n", #f, (unsigned long long)q->f, (unsigned long long)(v)); } } while (0)
        C(version, SC3_VERSION_MA); C(header_bytes, sizeof *q); C(seq_max, SC3_SEQ_MAX); C(eps_bits, SC3_EPS_BITS); C(theta_bits, SC3_THETA_BITS); C(kv_blocks, SC3_KV_NBLOCKS); C(kv_layout, SC3_KV_LAYOUT_STAGED); C(kv_type, SC3_KV_TYPE_ACTIVE); break; }
    printf("HEADER_CHECK %s\n", bad ? "FAIL" : "PASS"); fflush(stdout); _exit(bad); }
