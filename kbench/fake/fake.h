/* Natively compiled stand-in for the DSP side of kbench: the real kbench.c and kb_impl.c, with fake SDK calls and a fake sc3_qk_start / finish. */
#pragma once
#define _GNU_SOURCE 1
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>
#include <pthread.h>
#include <time.h>
#define FAKE(n) static inline int n
typedef pthread_t qurt_thread_t; typedef struct { int x; } qurt_thread_attr_t; typedef uintptr_t qurt_addr_t; typedef size_t qurt_size_t;
#define qurt_thread_attr_init(a) ((a)->x = 0)
#define qurt_thread_attr_set_stack_addr(a, b) ((void)(b))
#define qurt_thread_attr_set_stack_size(a, b) ((void)0)
#define qurt_thread_attr_set_priority(a, b) ((void)0)
#define qurt_thread_attr_set_name(a, b) ((void)0)
#define qurt_thread_get_id() 0
#define qurt_thread_get_priority(x) 100
static inline int qurt_thread_create(qurt_thread_t *t, qurt_thread_attr_t *a, void (*f)(void *), void *p) { (void)a; return pthread_create(t, NULL, (void *(*)(void *))f, p); }
static inline int qurt_thread_join(qurt_thread_t t, int *s) { *s = 0; return pthread_join(t, NULL); }
#define QURT_HVX_MODE_128B 1
#define qurt_hvx_lock(m) 0
#define qurt_hvx_unlock() 0
static inline uint64_t qurt_timer_get_ticks(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000u + (uint64_t)t.tv_nsec / 1000u; }
#define QURT_TIMER_TIMETICK_TO_US(x) (x)
enum { QURT_MEM_CACHE_INVALIDATE, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE };
extern uint8_t *fk_base; extern uint64_t fk_size;
static inline int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, int op, int w) { (void)op; (void)w; if (a % 4096 || a < (uintptr_t)fk_base || a + n > (uintptr_t)fk_base + fk_size) { printf("FAKE cache range outside the buffer\n"); exit(9); } return 0; }
#define HAP_PROT_READ 1
#define HAP_PROT_WRITE 2
void *HAP_mmap2(void *a, size_t n, int p, int f, int fd, long o); int HAP_munmap2(void *a, size_t n);
