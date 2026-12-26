"""extract.py: write real_checks.h, the session setup checks copied from sc3session_impl.c."""
f=open('candidate/engine/sc2/sc3_session_dsp/sc3session_impl.c').read()
def fn(sig):
    i=f.index(sig); return f[i:f.index('\n}\n',i)+3]
m=f.index('AEEResult engine_iface_session_init_ma('); i=f.index('    /* stage 45: header identity/dims/header==init-args */',m)
b=f[i:f.index('    /* stage 42: VTCM-need guard before acquiring */',i)]
import sys
q=''
if len(sys.argv)>2: # Quasar formats: the engine's own tile sizes
    k=open('candidate/engine/sc2/sc3_session_dsp/sc3_quasar_kern.c').read(); i=k.index('uint32_t sc3_qk_tile_bytes('); q='static '+k[i:k.index('\n}\n',i)+3]
    g=open('candidate/engine/dsp/gemv_kernels.c').read()
    i=g.index('static uint64_t tiled_act_per_kt(uint32_t mode) {'); q+=g[i:g.index('\nstatic ',i)+1]; i=g.index('static uint64_t tiled_act_bytes(uint32_t mode, uint64_t K) {'); q+=g[i:g.index('\n',i)+1]
    i=f.index('static uint64_t sc3_tile_bytes('); q+=f[i:f.index('\n',f.index('#define SC3_QK_MODE(m)',i))+1]
if len(sys.argv)>3: # 'any': the checks of MoE layers of any size (build the stand-in with SC3_MOE_ANY)
    P='candidate/engine/sc2/sc3_session_dsp/'; h=open(P+'sc3_quasar_kern.h').read(); ah=open(P+'sc3_moe_any.h').read(); ac=open(P+'sc3_moe_any.c').read()
    cut=lambda s,a,z: s[s.index(a):s.index(z,s.index(a))+len(z)]
    q+='#define INL static inline\n#include <stdatomic.h>\n'+cut(h,'#define SC3_QK_NT','#define SC3_QK_KMAX     4096u\n')+cut(h,'struct sc3_qk_map {','};')+'\n'+cut(h,'#define SC3_QK_ROW_SCALED','\n')
    q+=cut(k,'/* weight vectors per tile, scale','INL uint32_t av_of(')+cut(k,'uint32_t av_of(','\n')[len('uint32_t av_of('):]
    q+=cut(k,'INL uint32_t canon(','\n') if 'INL uint32_t canon(' in k else ''
    q+='static uint32_t sc3_qk_act_bytes(uint32_t mode, uint32_t K);\nstatic '+cut(k,'struct sc3_qk_map sc3_qk_map_of(','\n}\n')+'static '+cut(k,'uint32_t sc3_qk_act_bytes(uint32_t mode','\n}\n')
    q+=cut(ah,'#define SC3_MOEA_TOPK','/* 0 and the map')[:-len('/* 0 and the map')]+cut(ac,'static inline int float_mode','\nint sc3_moea_plan')[:-len('int sc3_moea_plan')]+'static '+cut(ac,'int sc3_moea_plan(','\n}\n').replace('NT)','SC3_QK_NT)')
    q+=fn('static struct sc3_moea_size sc3_moea_size_of(')+fn('static int sc3_moe_any_router(')+fn('static uint32_t sc3_moe_any_check(')
open(sys.argv[1],'w').write(q+fn('void sc3_probe_s_fill_regs(')+fn('static int32_t sc3_ma_stage48(struct')+
 'static int real_checks(struct sc3_ctx *c, uint32_t nth, uint32_t n_w, uint32_t n_s, uint64_t w0_size, uint64_t s_size, const uint64_t *slot_sizes, int ma_complete_at_init, int32_t *stage, uint32_t *arena_rc) {\n    uint64_t ma_exts[SC3_DESC_SLOTS]; memset(ma_exts, 0, sizeof ma_exts);\n'+b+'    return 0;\n}\n')
