/* Included by sc3session_impl.c (SC3_TWINS): the changing over of dsp/sc3_twin.h. The two stacks of a thread are the halves of one block aligned to its size, so the stack pointer tells
 * which pair is running, and QuRT's limit for the thread's stack (the lower end of the block) holds for both. */
#define SC3_TWIN_BLOCK (2u * SC3_P3_STK_BYTES)
#ifdef SC3_TWIN_SESSION
struct sc3_twin { uintptr_t block; void *sp[2]; uint32_t on, second, locks, hvx, turn; struct sc3_p3_worker *w[2]; uint32_t session; }; /* session: half 0 answers requests (w[0] is NULL) */
static struct sc3_twin g_twin[SC3_P3_NWORKERS / 2u + 1u]; static uint32_t g_twins;
#else
struct sc3_twin { uintptr_t block; void *sp[2]; uint32_t on, second, locks, hvx, turn; struct sc3_p3_worker *w[2]; }; /* on: the half that runs; second: the lower one still lives */
static struct sc3_twin g_twin[SC3_P3_NWORKERS / 2u]; static uint32_t g_twins;
#endif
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
    struct sc3_twin *t = sc3_twin_here(); if (!t) return lock ? (qurt_hvx_lock)(QURT_HVX_MODE_128B) : (qurt_hvx_unlock)();
    if (lock) { if (t->locks++ == 0u) t->hvx = (qurt_hvx_lock)(QURT_HVX_MODE_128B) == 0; if (t->hvx) return 0; t->locks--; return -1; }
    return --t->locks == 0u ? (qurt_hvx_unlock)() : 0;
}
/* Nothing to do: sleep, unless the other share is still at work here. Every wake-up signals both shares' semaphores, so the thread sleeps on them in turn: a signal left on one of them
 * only ends one sleep at once, and none pile up. (qurt_sem_try_down would do, but not every NPU is known to have it.) */
static void sc3_share_sleep(struct sc3_ctx *c, uint32_t idx) {
    struct sc3_twin *t = sc3_twin_here(); if (t && t->second && t->locks) { sc3_share_yield(); return; }
#ifdef SC3_TWIN_SESSION
    /* share 0 beside the session never sleeps: that would stop the session. It only takes the signals meant for it (no one else takes them, so none of these waits), and gives the turn back */
    if (t && t->session) { while (qurt_sem_get_val(&c->pool_go[idx]) != 0u) (void)qurt_sem_down(&c->pool_go[idx]); sc3_share_yield(); return; }
#endif
    if (t) { idx = t->w[t->turn]->idx; t->turn ^= 1u; }
    (void)qurt_sem_down_timed(&c->pool_go[idx], 10000);
}
static void sc3_p3_worker_fn(void *arg);
static void sc3_twin_second(void *arg) { struct sc3_twin *t = arg; sc3_p3_worker_fn(t->w[1]); t->second = 0u; t->on = 0u; void *gone; sc3_twin_switch(&gone, t->sp[0]); }
static void sc3_twin_thread(void *arg) {
    struct sc3_twin *t = arg; t->on = 1u; t->second = 1u; sc3_twin_start(&t->sp[0], (void *)(t->block + SC3_P3_STK_BYTES), sc3_twin_second, t); /* back at its first yield */
    sc3_p3_worker_fn(t->w[0]); while (t->second) sc3_share_yield();
}
#ifdef SC3_TWIN_SESSION
/* v73: four vector units for eight shares, so the session's own share (7) has one beside it, too: share 0. Its requests then come to a thread of this library whose stack is a twin's block
 * (the queue's callback runs on a stack of the system, which cannot be one: QuRT ends a thread whose stack pointer leaves its stack). The callback only wakes this thread; a request is answered
 * here as it was there. Share 0 gets its turn wherever the session waits: for the pool (SC3_POOL_WAITING), in the steps' own waits (SC3_YIELD) and for transfers (gg_pop_timeout). */
static void sc3_process(struct sc3_ctx *c); static void sc3_p3_pool_stop(struct sc3_ctx *c);
static void sc3_twin_session(void *arg) {
    struct sc3_twin *t = arg; struct sc3_ctx *c = t->w[1]->c; t->on = 1u; t->second = 1u; sc3_twin_start(&t->sp[0], (void *)(t->block + SC3_P3_STK_BYTES), sc3_twin_second, t); /* share 0, up to its first change */
    for (;;) {
        (void)qurt_sem_down(&c->sess_go); /* share 0 waits with it: it has nothing to do before a request */
        if (atomic_load_explicit(&c->pool_abort, memory_order_acquire)) break;
        if (c->queue) sc3_process(c);
    }
    while (t->second) sc3_share_yield(); /* share 0 sees pool_abort and ends */
}
static int sc3_twin_session_start(struct sc3_ctx *c, int prio) {
    struct sc3_p3_worker *o = &c->pool_workers[0]; o->c = c; o->idx = 0u;
    c->sess_stk = (uint8_t *)memalign(SC3_TWIN_BLOCK, SC3_TWIN_BLOCK); if (!c->sess_stk) { sc3_p3_pool_stop(c); return -1; }
    struct sc3_twin *t = g_twin + g_twins; *t = (struct sc3_twin){ .block = (uintptr_t)c->sess_stk, .w = { NULL, o }, .session = 1u }; g_twins++;
    qurt_sem_init_val(&c->sess_go, 0); qurt_thread_attr_t ta; qurt_thread_attr_init(&ta); qurt_thread_attr_set_stack_addr(&ta, c->sess_stk); qurt_thread_attr_set_stack_size(&ta, SC3_TWIN_BLOCK);
    qurt_thread_attr_set_priority(&ta, (unsigned short)prio); qurt_thread_attr_set_name(&ta, "sc3-session"); qurt_thread_attr_set_detachstate(&ta, QURT_THREAD_ATTR_CREATE_JOINABLE);
    if (qurt_thread_create(&c->sess_tid, &ta, sc3_twin_session, t) != 0) { qurt_sem_destroy(&c->sess_go); free(c->sess_stk); c->sess_stk = NULL; sc3_p3_pool_stop(c); return -2; }
    c->sess_on = 1u; return 0;
}
/* from sc3_p3_pool_stop, after pool_abort, on another thread than the session's */
static void sc3_twin_session_stop(struct sc3_ctx *c) {
    if (!c->sess_on) return;
    (void)qurt_sem_up(&c->sess_go); int status = 0; (void)qurt_thread_join(c->sess_tid, &status);
    qurt_sem_destroy(&c->sess_go); free(c->sess_stk); c->sess_stk = NULL; c->sess_on = 0u;
}
#endif
/* How many threads compute, the session's own included: as many as there are vector units, at most eight; the host may ask for fewer, for tests (bits 8 to 15 beside the power mode).
 * Tried and dropped: eight threads that hand six units round (2026-12-26): as fast for single tokens, slower for prompts, and a system call for every hand-over. */
/* Eight shares on six threads: two threads carry two, four carry one. While all shares were equal, everybody waited for those two, and writing was faster on five threads (2026-12-27: 43.9 instead of 45.9 ms a token).
 * Since the experts are dealt out by work, for single tokens and for checks of drafts (sc3_moe_few_deal.h), the sixth thread pays: on an AYN Odin 3 Portal (v79, IQ2_XXS, 32k context, 2026-12-28) a token takes 0.2 to 0.5 ms less
 * on the NPU, a check of 2 tokens 46.1 instead of 47.7 ms, of 8 tokens 77.8 instead of 84.9. And the pool stays the same between prompts and writing.
 * one = 1: for tokens written one or two at a time, and for checks of drafts, up to 8 tokens. The host may ask, for tests: bits 8 to 15 beside the power mode for everything, bits 16 to 23 for single tokens (5: the pool is made anew when single tokens follow a batch, and the other way round) */
static uint32_t g_share_now; static int g_share_prio;
static uint32_t sc3_share_threads(const struct sc3_ctx *c, int one) {
#ifdef SC3_TWIN_SESSION
    (void)c; (void)one; return 4u; /* v73: always; the pool is never made anew, which the session's own thread could not do (sc3_share_fit) */
#endif
    uint32_t n = (uint32_t)(qurt_hvx_get_units() >> 8) & 0xFFu; if (!n || n > 8u) n = 8u; const uint32_t m = c->hdr ? c->hdr->power_mode : 0u, w = m >> 8 & 0xFFu, s = m >> 16 & 0xFFu;
    if (one && s && s < n) return s; if (one && s) return n; return w && w < n ? w : n; }
static int sc3_p3_pool_init(struct sc3_ctx *c); static void sc3_p3_pool_stop(struct sc3_ctx *c);
/* before a request, while nobody works. 0; else there is no pool any more and the session is over */
static int sc3_share_fit(struct sc3_ctx *c, int one) { const uint32_t n = sc3_share_threads(c, one); if (n == g_share_now) return 0; sc3_p3_pool_stop(c); g_share_now = n; const int rc = sc3_p3_pool_init(c); if (rc) c->pool_created = 0u; /* nobody left to wait for at the end; every step refuses without a full pool */ return rc; }
