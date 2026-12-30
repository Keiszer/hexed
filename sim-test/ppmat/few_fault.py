"""few_fault.py FILE KIND: plants a fault in a copy of sc3_pp_mat_few.inc; few and few-half: none"""
import sys
F = {'ready': ('GETF(&o->ready[p + n]) == o->q', '1'), 'place': ('GETF(&o->mul) >= few_free(o, s / o->q)', '1'), 'inputs': (' || GETF(&o->acts) < o->na) return 0;', ') return 0;'),
     'ones': ('if (!tid && o->q == 1u) few_ones(o);', ''), 'gap': ('+ k) * o->rb, m->K, NULL', '+ k) * o->sb, m->K, NULL'), 'gap2': ('- h * o->sb, m->K, m->ord, h, m->vtcm + o->o_pair + few_place(o, s / 2u) * o->pb, (float *)((uintptr_t)sc - h * 128u), (int32_t *)((uintptr_t)su - h * 128u));', '- h * o->rb, m->K, m->ord, h, m->vtcm + o->o_pair + few_place(o, s / 2u) * o->pb, (float *)((uintptr_t)sc - h * 128u), (int32_t *)((uintptr_t)su - h * 128u));'),
     'late': ('GETF(&o->mul) < le(o->np, (u + 1u) * o->ps)', 'GETF(&o->mul) < le(o->np, u * o->ps)'), 'other': ('y[0] = Q6_V_lo_W(w); if (r + 1u < n) y[m->ys / 64u] = Q6_V_hi_W(w);', 'y[0] = Q6_V_hi_W(w); if (r + 1u < n) y[m->ys / 64u] = Q6_V_lo_W(w);'), 'unloaded': ('if ((rc = few_to(o, r, tid, o->th[tid].wq[b]))) return rc;', '')}
f, k = sys.argv[1:]; k = k.removeprefix('few').removeprefix('-half').removeprefix('-')
if k: s = open(f).read(); a, b = F[k]; assert s.count(a) == 1, (k, s.count(a)); open(f, 'w').write(s.replace(a, b))
