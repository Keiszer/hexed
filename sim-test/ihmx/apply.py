"""apply.py: puts the probe of the integer products into a copy of the engine source (TEST ONLY; build.sh takes it out again)."""
import shutil
D='candidate/engine/sc2/sc3_session_dsp/'; T='sim-test/ihmx/'; H='candidate/engine/sc2/'
def ed(f,a,b):
    s=open(f).read(); assert s.count(a)==1,(f,s.count(a),a[:90]); open(f,'w').write(s.replace(a,b))
ed(D+'sc3_pp_session.inc','static int sc3_pp_gdn_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {\n','#include "ih_test.inc"\nstatic int sc3_pp_gdn_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {\n    if (ih.on) return sc3_ih_share(c, tid);\n')
a='''            } else if (req.op == SC3_OP_QWEN4_GDN_BATCH) {
                const struct sc3_header *hdr = c->hdr;
'''
ed(D+'sc3session_impl.c',a,'''            } else if (req.op == SC3_OP_QWEN4_GDN_BATCH && req.flags == 0x4948u) {
                extern int sc3_ih_run(struct sc3_ctx *c, uint32_t cap);
                touched_arena = 1; const int rc = sc3_ih_run(c, req.R); if (rc) { rsp.status = SC3_ST_BAD_ARG; rsp.aux = (uint32_t)-rc; } else { rsp.status = SC3_ST_OK; rsp.aux = 0; rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0; }
'''+a)
for f in ('ih_test.inc','ih_case.h'): shutil.copy(T+f,D+f)
g=open(H+'sc3_pp_gdn_main.c').read(); assert g.count('int main(int argc, char **argv) {')==1
open(H+'gdn_part.c','w').write(g.replace('int main(int argc, char **argv) {','int gdn_unused_main(int argc, char **argv); int gdn_unused_main(int argc, char **argv) {'))
shutil.copy(T+'ih_main.c',H+'sc3_pp_gdn_main.c'); shutil.copy(T+'ih_case.h',H+'ih_case.h')
