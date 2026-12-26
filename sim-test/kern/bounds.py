"""Check that every tiled mode's DDR reads stay inside the host buffer. Size functions are compiled from m2_impl.c itself.
Thread 0 copies 8 bytes at R*nb*ppb_for(mode) (a debug read of the old scale area) before the timed work."""
import re, subprocess, sys, tempfile
from pathlib import Path
s = re.sub(r'/\*.*?\*/', '', Path(sys.argv[1]).read_text(), flags=re.S); f = ''
for n in ('pk_w', 'pk_b', 'pk_s', 'pk_x', 'ppb_for', 'tiled_mode', 'tiled_act_per_kt', 'tiled_tile_bytes', 'tiled_act_bytes'):
    i = re.search(rf'^static (inline )?(__attribute__\(\(always_inline\)\) )?\w+ {n}\([^;]*?\) *\{{', s, re.M).start(); e = s.index('{', i); d = 0
    while True:
        d += {'{': 1, '}': -1}.get(s[e], 0); e += 1
        if not d: break
    f += s[i:e]+'\n'
modes = sys.argv[2].split(); shapes = [(256,1024),(264,2048),(1056,1024),(1056,8192),(12096,8192)]
c = '#include <stdint.h>\n#include <stdio.h>\n'+f+'int main(){ int bad=0; int M[]={'+','.join(modes)+'}; long S[][2]={'+','.join('{%d,%d}'%x for x in shapes)+'''};
for(unsigned a=0;a<sizeof M/sizeof*M;a++) for(unsigned b=0;b<sizeof S/sizeof*S;b++){ int m=M[a]; uint64_t R=S[b][0],K=S[b][1]; if(!tiled_mode(m)) continue;
 uint64_t out=(8*((R/8+31)/32)*(K/32)*tiled_tile_bytes(m)+tiled_act_bytes(m,K)+7)&~7ull, buf=out+R*4+4096, rd=R*(K/256)*ppb_for(m)+8;
 if(rd>buf){ printf("OUT OF BOUNDS mode %d %lux%lu: reads to %lu of %lu\\n",m,R,K,rd,buf); bad=1; } } puts(bad?"BOUNDS FAIL":"BOUNDS PASS"); return bad; }'''
d = tempfile.mkdtemp(); Path(d, 'b.c').write_text(c); subprocess.run(['gcc', '-w', '-o', d+'/b', d+'/b.c'], check=True); sys.exit(subprocess.run([d+'/b']).returncode)
