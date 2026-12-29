/* Included by sc3session_impl.c (SC3_TWINS): the changing over of dsp/sc3_twin.h. The two stacks of a thread are the halves of one block aligned to its size, so the stack pointer tells
 * which pair is running, and QuRT's limit for the thread's stack (the lower end of the block) holds for both. */
#define SC3_TWIN_BLOCK (2u * SC3_P3_STK_BYTES)
struct sc3_twin { uintptr_t block; void *sp[2]; uint32_t on, second, locks, hvx, turn; struct sc3_p3_worker *w[2]; }; /* on: the half that runs; second: the lower one still lives */
static struct sc3_twin g_twin[SC3_P3_NWORKERS / 2u]; static uint32_t g_twins;
/* The registers that a called function must keep, r31 and r30 by allocframe. */
void sc3_twin_switch(void **from, void *to); void sc3_twin_start(void **from, void *top, void (*fn)(void *), void *arg);
#define SC3_TWIN_SAVE "{ allocframe(#48) }\n{ memd(r29+#0)=r17:16; memd(r29+#8)=r19:18 }\n{ memd(r29+#16)=r21:20; memd(r29+#24)=r23:22 }\n{ memd(r29+#32)=r25:24; memd(r29+#40)=r27:26 }\n{ memw(r0+#0)=r29 }\n"
__asm__(".text\n.p2align 5\n.globl sc3_twin_switch\n.hidden sc3_twin_switch\n.type sc3_twin_switch,@function\nsc3_twin_switch:\n" SC3_TWIN_SAVE
        "{ r29=r1; r30=add(r1,#48) }\n{ r17:16=memd(r29+#0); r19:18=memd(r29+#8) }\n{ r21:20=memd(r29+#16); r23:22=memd(r29+#24) }\n{ r25:24=memd(r29+#32); r27:26=memd(r29+#40) }\n{ dealloc_return }\n"
        ".size sc3_twin_switch,.-sc3_twin_switch\n.p2align 5\n.globl sc3_twin_start\n.hidden sc3_twin_start\n.type sc3_twin_start,@function\nsc3_twin_start:\n" SC3_TWIN_SAVE
        "{ r29=r1; r30=#0 }\n{ r0=r3; callr r2 }\n1: { jump 1b }\n.size sc3_twin_start,.-sc3_twin_start\n");
static struct sc3_twin *sc3_twin_here(void) { uintptr_t sp; __asm__("%0=r29" : "=r"(sp)); sp &= ~(uintptr_t)(SC3_TWIN_BLOCK - 1u); for (uint32_t i = 0; i < g_twins; i++) if (g_twin[i].block == sp) return g_twin + i; return NULL; }
__attribute__((noinline)) void sc3_share_yield(void) {
    struct sc3_twin *t = sc3_twin_here(); if (!t || !t->second) return;
    const uint32_t me = t->on; t->on = 1u - me; sc3_twin_switch(&t->sp[me], t->sp[1u - me]);
}
/* HVX is locked once for a thread */
static int sc3_share_hvx(int lock) {
    struct sc3_twin *t = sc3_twin_here(); if (!t) return lock ? qurt_hvx_lock(QURT_HVX_MODE_128B) : qurt_hvx_unlock();
    if (lock) { if (t->locks++ == 0u) t->hvx = qurt_hvx_lock(QURT_HVX_MODE_128B) == 0; if (t->hvx) return 0; t->locks--; return -1; }
    return --t->locks == 0u ? qurt_hvx_unlock() : 0;
}
/* Nothing to do: sleep, unless the other share is still at work here. Every wake-up signals both shares' semaphores, so the thread sleeps on them in turn: a signal left on one of them
 * only ends one sleep at once, and none pile up. (qurt_sem_try_down would do, but not every NPU is known to have it.) */
static void sc3_share_sleep(struct sc3_ctx *c, uint32_t idx) {
    struct sc3_twin *t = sc3_twin_here(); if (t && t->second && t->locks) { sc3_share_yield(); return; }
    if (t) { idx = t->w[t->turn]->idx; t->turn ^= 1u; }
    (void)qurt_sem_down_timed(&c->pool_go[idx], 10000);
}
static void sc3_p3_worker_fn(void *arg);
static void sc3_twin_second(void *arg) { struct sc3_twin *t = arg; sc3_p3_worker_fn(t->w[1]); t->second = 0u; t->on = 0u; void *gone; sc3_twin_switch(&gone, t->sp[0]); }
static void sc3_twin_thread(void *arg) {
    struct sc3_twin *t = arg; t->on = 1u; t->second = 1u; sc3_twin_start(&t->sp[0], (void *)(t->block + SC3_P3_STK_BYTES), sc3_twin_second, t); /* back at its first yield */
    sc3_p3_worker_fn(t->w[0]); while (t->second) sc3_share_yield();
}
/* How many threads compute, the session's own included: as many as there are vector units, at most eight; the host may ask for fewer, for tests (bits 8 to 15 beside the power mode).
 * Tried and dropped: eight threads that hand six units round (2026-12-26): as fast for single tokens, slower for prompts, and a system call for every hand-over. */
/* Eight shares on six threads: two threads carry two, four carry one. While all shares were equal, everybody waited for those two, and writing was faster on five threads (2026-12-27: 43.9 instead of 45.9 ms a token).
 * Since the experts are dealt out by work, for single tokens and for checks of drafts (sc3_moe_few_deal.h), the sixth thread pays: on an AYN Odin 3 Portal (v79, IQ2_XXS, 32k context, 2026-12-28) a token takes 0.2 to 0.5 ms less
 * on the NPU, a check of 2 tokens 46.1 instead of 47.7 ms, of 8 tokens 77.8 instead of 84.9. And the pool stays the same between prompts and writing.
 * one = 1: for tokens written one or two at a time, and for checks of drafts, up to 8 tokens. The host may ask, for tests: bits 8 to 15 beside the power mode for everything, bits 16 to 23 for single tokens (5: the pool is made anew when single tokens follow a batch, and the other way round) */
static uint32_t g_share_now; static int g_share_prio;
static uint32_t sc3_share_threads(const struct sc3_ctx *c, int one) {
    uint32_t n = (uint32_t)(qurt_hvx_get_units() >> 8) & 0xFFu; if (!n || n > 8u) n = 8u; const uint32_t m = c->hdr ? c->hdr->power_mode : 0u, w = m >> 8 & 0xFFu, s = m >> 16 & 0xFFu;
    if (one && s && s < n) return s; if (one && s) return n; return w && w < n ? w : n; }
static int sc3_p3_pool_init(struct sc3_ctx *c); static void sc3_p3_pool_stop(struct sc3_ctx *c);
/* before a request, while nobody works. 0; else there is no pool any more and the session is over */
static int sc3_share_fit(struct sc3_ctx *c, int one) { const uint32_t n = sc3_share_threads(c, one); if (n == g_share_now) return 0; sc3_p3_pool_stop(c); g_share_now = n; const int rc = sc3_p3_pool_init(c); if (rc) c->pool_created = 0u; /* nobody left to wait for at the end; every step refuses without a full pool */ return rc; }
