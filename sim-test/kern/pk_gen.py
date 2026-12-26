"""argv: kernel source (m2_impl.c or pk_kern.c with @TAB@ filled) -> argv[2] simulator timing test. Prints cycles per 32x32 tile."""
import re, sys
s = open('m2/m2_impl.c').read(); k = open(sys.argv[1]).read() if sys.argv[1] != 'm2/m2_impl.c' else ''.join(l+'\n' for l in s.split('\n') if re.match(r'static inline .* int pk_[wsxb]\(int m\)', l)) + s[s.index('#define PKT('):s.index('\n}\n', s.index('static int pk_dispatch('))+3]; t = open('sim-test/kern/f8_full.c').read()
def fn(sig):
    i = s.index(sig); i = s.rindex('\n', 0, i)+1; return s[i:s.index('\n}\n', i)+3]
def arr(n):
    i = s.index(' '+n+'['); i = s.rindex('\n', 0, i)+1; return s[i:s.index('};', i)+2]+'\n'
o = t[:t.index('static inline HVX_Vector f8_e4m3')].replace('uint64_t K; uint32_t tidx, reps;', 'uint64_t K; uint32_t tidx, reps, mode;')
o = o.replace('__attribute__((noinline)) int gg_push', 'static int nocopy;\n__attribute__((noinline)) int gg_push').replace('memcpy((void*)(uintptr_t)d', 'if(!nocopy) memcpy((void*)(uintptr_t)d')
o += arr('iq2_tab3')+fn('static inline HVX_Vector fp16x32seq_to_fp32')+k
o += open('sim-test/kern/pk_main.c').read()
open(sys.argv[2], 'w').write(o)
