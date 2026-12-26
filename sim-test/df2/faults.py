"""faults.py FILE FAULT: plants one fault in a copy of sc3_dflash2.c. Exit 1 if its place is not found exactly once."""
import sys
F = {
 # numbers
 'side':   ('conv64(d, base, 1u, j,', 'conv64(d, base, 0u, j,'),
 'before': ('t ? real(two(out, t - 1u, j), both(sd, g)) : Q6_V_vzero(), t != 0u)', 'Q6_V_vzero(), 0u)'),
 'factor': ('Q6_Vh_vsplat_R(t ? kf[t - 1u] : 0)', 'Q6_Vh_vsplat_R(t ? kf[t] + 1024u : 0)'),
 'angle':  ('(r < o->M ? o->n + r : r - o->M) * 128u', '(r < o->M ? r : r - o->M) * 128u'),
 'gate':   ('over_gate(SF(Q6_V_lo_W(n)), Q6_V_lo_W(w))', 'over_gate(SF(Q6_V_lo_W(n)), Q6_V_hi_W(w))'),
 # places of the attention
 'causal': ('ok[0] = Q6_Q_vsetq2_R(4u * (t + 1u))', 'ok[0] = Q6_Q_vsetq2_R(4u * o->M)'),
 'oldest': ('o->lim[1u + o->pos % 2048u / 32u][1] = o->pos % 32u;', '(void)0;'),
 'slot':   ('c = r < o->M ? r : slot % 32u', 'c = r < o->M ? r : (slot + 1u) % 32u'),
 'zero':   ('if (tid == 0u && o->M) for (uint32_t kh', 'if (0) for (uint32_t kh'),
 'back':   ('(dma_addr_t)(to + kh * 524288ull + at * 8192ull)', '(dma_addr_t)(to + kh * 524288ull + (at ^ 1u) * 8192ull)'),
 # order of the threads and transfers
 'params': ('TURN(o->th[tid].par) <= get(&o->secs) + 1u', 'TURN(o->th[tid].par) <= get(&o->secs) + 2u'),
 'free':   ('get(&o->freed) + SLOTS)', 'get(&o->freed) + SLOTS + 14u)'),
 'here':   ('return get(&o->landed[s % SLOTS]) == s + 1u;', 'return 1;'),
 'stored': ('return !o->th[tid].store;', 'return 1;'),
 # the best tokens
 'lost':   ('const uint32_t fr = first + low / per * SC3_DF2_GROUP;', 'const uint32_t fr = first + (low + per) / per * SC3_DF2_GROUP;'),
 'limit':  ('o->thr[t] = low;', 'o->thr[t] = low + 0x300u;'),
 'lists':  ('for (uint32_t i = 0; i < SC3_DF2_HVX; i++) { const struct sc3_df2_top *a', 'for (uint32_t i = 0; i < 4u; i++) { const struct sc3_df2_top *a'),
 'rows':   ('a[n] = o->vtcm + O_XS + (t[n] - 1u) * 131072u;', 'a[n] = o->vtcm + O_XS;'),
}
s = open(sys.argv[1]).read(); a, b = F[sys.argv[2]]
if s.count(a) != 1: print(s.count(a), a); sys.exit(1)
open(sys.argv[1], 'w').write(s.replace(a, b))
