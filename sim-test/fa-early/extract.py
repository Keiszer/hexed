"""extract.py OUT [fault]: the engine's own attention control code, both paths. Faults: 1 output strips queued before the query matrix is done with the slots, 2 no emptying after an error,
3 the value matrix's rows written as the key's, 4 the output input staged by one block too few, 5 decode over one row too few, 6 key strips where the value strips go, 7 (selected rows) the list ignored.
With SC3_QWEN4_AHEAD: a the strips after the early ones queued into slots still in use, c the key strips queued before the early ones are used up; with SC3_QWEN4_FA_ROWS too: d the finished 32 rows not written back, e a slot filled again before it is read; with the selected rows side by side (KEEP=1): g the newest groups not written back, h new groups taken from their place at once, i rows held although others changed them, j new groups not copied to their places, k a new group brought into the block's own place, l the newest groups taken from memory."""
import sys
X = 'candidate/engine/sc2/sc3_session_dsp/'; f = open(X + 'sc3session_impl.c').read(); p = open(X + 'sc3_fa_early.inc').read()
def func(a): i = f.index(a); return f[i:f.index('\n}\n', i) + 3]
i = f.index('/* The whole attention in one hand-off. 1 = done'); run = f[i:f.index('\n}\n', f.index('static int sc3_fa_early_run(', i)) + 3]
o = p[:p.index('static int sc3_fa_early_share(')] + func('static int sc3_gdn_early_job(') + run + func('static int sc3_fa_run_token(struct sc3_ctx *c, const struct sc3_fa_layer *fl')
if 'static void sc3_ahead_attention(' in f: o += '#ifdef SC3_QWEN4_AHEAD\n' + func('static void sc3_ahead_attention(') + '#endif\n'
F = {'0': None, 'd': ('c->fa_pos % 32u == 31u', 'c->fa_pos % 32u == 32u'), 'g': ('sc3_fak_clean(to, 1152u);', ''), 'h': ('R->at[s][m][g] = !F[g] ? slot', 'R->at[s][m][g] = 1 ? slot'), 'i': ('if (K->next != pos || pos == 0u) memset', 'if (pos == 0u || !K->group[1]) memset'),
     'j': ('    R->copied = 1u;\n', '    R->copied = 1u; return 0;\n'), 'l': ('return group * 4u + 4u <= c->fa_mem; }', 'return 1; }'),
     'k': ('in ? slot + SC3_FAE_LOAD_B + m * (SC3_FAE_LOAD_B / 2u) + k * 1152u : NULL;', 'in ? slot + m * (SC3_FAE_LOAD_B / 2u) + g * 1152u : NULL;'),
     'e': ('if (R->pushed < R->n && (rc = sc3_fae_load(c, L, tid)) != 0) return rc; /* into the slot just read */', ''),
     'a': ('q[0].cap = 0u; }', '}'), 'c': ('for (uint32_t i = 0; i < 2u; i++) for (struct sc3_qk_run *p = &L->p[i]; p->done < p->n;) {', 'if ((rc = sc3_qk_run_push(&q[1], &L->f)) != 0) return rc;\n        for (uint32_t i = 0; i < 2u; i++) for (struct sc3_qk_run *p = &L->p[i]; p->done < p->n;) {'),
     '1': ('if (part == 2u) {\n', 'if (part == 2u) {\n        kv = vt + SC3_FAE_ACT + tid * 0x10000u;\n'), '2': ('(void)sc3_gdn_opt_phase(c, 45u);', ';'), '3': ('dv, a->x, a->v,', 'dv, a->x, a->k,'),
     '4': ('2u * tid, 2u * tid + 2u); /* the two', '2u * tid, 2u * tid + 1u); /* the two'), '7': ('c->fa_n_vis = a->n;', 'c->fa_n_vis = a->n; c->fa_sel = NULL;'), '5': ('c->fa_n_vis = a->n;', 'c->fa_n_vis = a->n - (a->n > 1u);'), '6': ('kv + i * (SC3_FAE_KV_T / 2u)', 'kv')}[sys.argv[2] if len(sys.argv) > 2 else '0']
if len(sys.argv) > 2 and sys.argv[2] == 'e': o = o.replace('if ((rc = sc3_qk_fifo_to(&L->f, R->seq[s])) != 0) return rc;', 'if (R->pushed < R->n && (rc = sc3_fae_load(c, L, tid)) != 0) return rc; if ((rc = sc3_qk_fifo_to(&L->f, L->f.in)) != 0) return rc;')
if len(sys.argv) > 2 and sys.argv[2] == 'k': # the same place for the old rows and the new group: right only if the transfers finish in order
    for a, b in (('if (in) from[k++] = G[g]; }', 'if (in) { at[k] = g; from[k++] = G[g]; } }'), ('static const uint32_t to[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };', 'uint32_t at[8];'), ('sc3_fak_move(L, slot + SC3_FAE_LOAD_B + m * (SC3_FAE_LOAD_B / 2u), (m ? c->fa_v_cache : c->fa_k_cache) + R->head, to, from, k)', 'sc3_fak_move(L, slot + m * (SC3_FAE_LOAD_B / 2u), (m ? c->fa_v_cache : c->fa_k_cache) + R->head, at, from, k)')): assert o.count(a) == 1, a; o = o.replace(a, b)
if F: assert o.count(F[0]) == 1, o.count(F[0]); o = o.replace(*F)
open(sys.argv[1], 'w').write(o)
if '/* First weights of a block, queued by' in f: i = f.index('/* First weights of a block, queued by'); open(sys.argv[1].rsplit('/', 1)[0] + '/ahead_struct.h', 'w').write(f[i:f.index('#endif\nstruct sc3_ctx {', i)])
