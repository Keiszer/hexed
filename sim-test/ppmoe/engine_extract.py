"""engine_extract.py OUT [fault]: the engine's request handler, wake-up, hand-over, worker loop and session code of the batched MoE block, copied from the source."""
import os, sys
GDN = os.environ.get("PART") == "gdn"
X = 'candidate/engine/sc2/sc3_session_dsp/'; f = open(X+'sc3session_impl.c').read(); p = open(X+'sc3_pp_session.inc').read()
def take(sig):
    i = f.index(sig)
    while f[i:f.index('\n', i)].rstrip().endswith(';'): i = f.index(sig, i+1) # a declaration
    return f[i:f.index('\n}\n', i)+3]
w = take('static void sc3_p3_worker_fn(void *arg) {'); i = w.index('#ifdef SC3_P3_W2'); j = w.index('#else\n    for (;;)'); k = w.index('#endif\n', j); w = w[:i]+w[i:j].split('\n', 1)[1]+w[k+7:] # the loop every build uses
w = w.replace(' SC3_STEPS_POOL(j.job_kind)', '') # the general models' steps are not in this test
cond = '} else if ((j.job_kind >= 31u && j.job_kind <= 36u) || (j.job_kind >= SC3_PP_KIND0 && j.job_kind <= 53u) || j.job_kind == 56u) {'; assert w.count(cond) == 1
i = w.index('const struct sc3_p3_job j = c->p3_job;'); d = w[w.index(cond):]; d = d[:d.index('#endif')]; i2 = i+len('const struct sc3_p3_job j = c->p3_job;') # only this block's job is dispatched
e = w.index('#ifdef SC3_QK_PROF\n            pw->ring->pf_busy'); body = w[w.index('int trc = sc3_tok_share('):]; body = body[:body.index('#endif')]
w = w[:i2]+'\n if (0) {\n '+cond+'\n '+body+' } else DIE("job not taken: kind %u", j.job_kind);\n }\n'+w[e:]
q = 'if (gen == my_gen) { SC3_YIELD(); continue; }'; assert w.count(q) == 1; w = w.replace(q, 'if (gen == my_gen) { SC3_YIELD(); sched_yield(); continue; }')
T = open(X+'sc3_twin.inc').read(); T = T[T.index('static int sc3_share_hvx('):T.index('static void sc3_p3_worker_fn(void *arg);')] # with twins/twins.h: the engine's own sleep of two shares on one thread
h = f[f.index('} else if (req.op == SC3_OP_QWEN4_%s_BATCH) {' % ('GDN' if GDN else 'MOE')):]; h = h if GDN else h[:h.index('#ifdef SC3_CHAIN_PAIR')]
if GDN: # up to the end of the condition around the request, past the conditions inside it
    n = at = 0
    for l in h.split('\n'):
        t = l.strip()
        if t.startswith('#if'): n += 1
        elif t.startswith('#endif'):
            if not n: break
            n -= 1
        at += len(l)+1
    h = h[:at]
i = p.index('static int sc3_pp_share('); k = p.index('static int sc3_pp_gdn_share('); e = p.index('#ifdef SC3_QWEN4_HC\n'); p = p[:i]+(p[k:e] if GDN else p[i:k])
p = p.replace('asm volatile("pause(#64)");', 'sched_yield();')
F = {'no-flush': ('    qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);', '   '), 'no-wake': ('    sc3_moe_pool_wake(c);', '    '), 'no-sleep': ('    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);\n', ''), 'no-writeback': ('    sc3_ppl_flush(); /* the state is back in memory, as one token at a time expects it */\n', ''), 'no-clean': ('    sc3_ppl_flush(); /* x moves by DMA;', '    /* x moves by DMA;'), 'no-drain': ('sc3_moeo_drain(r)', '0'), 'keeps-lock': ('HAP_compute_res_hmx_unlock(c->vtcm_rctx);', ';'), 'lock-ignored': ('(rc = HAP_compute_res_hmx_lock(c->vtcm_rctx)) != 0', '(HAP_compute_res_hmx_lock(c->vtcm_rctx), 0)')}
if len(sys.argv) > 2:
    if sys.argv[2] == 'not-taken': x = ' || (j.job_kind >= SC3_PP_KIND0 && j.job_kind <= 53u)'; assert w.count(x) == 1; w = w.replace(x, '')
    elif sys.argv[2] == 'size': a = 'SC3_PP_X_OFF(hdr) + SC3_PP_BYTES(req.R, hdr->ma_flags) > c->s_size'; assert h.count(a) == 1; h = h.replace(a, '0')
    else: a, b = F[sys.argv[2]]; assert p.count(a) == 1, a; p = p.replace(a, b)
open(sys.argv[1], 'w').write('#include <stddef.h>\n#ifndef SC3_YIELD\n#define SC3_YIELD() ((void)0) /* sched_yield stands beside it */\n#endif\n#define SC3_E_MARK(c, k) ((void)0)\n#define SC3_QUICK 0\n#define SC3_COUNT_QUICK(c) ((void)0)\n#define SC3_NO_TICKS 0\n'+take('static void sc3_moe_pool_wake(')+take('static int sc3_tok_phase(')+p+'#ifdef SC3_TWINS\n'+T+'#endif\n'+w+'static void request(struct sc3_ctx *c, struct sc3_req req, struct sc3_rsp *out) { struct sc3_rsp rsp = *out; int touched_arena = 0; if (0) {\n'+h+'} *out = rsp; (void)touched_arena; }\n')
