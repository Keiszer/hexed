/* S-C3 Phase 1 independent validator (host-only).
 *
 * INDEPENDENCE: this translation unit is standalone. It does not
 * include sc3_repack.h and does not link sc3_repack.c: it carries its
 * own mmap GGUF parser, its own integer fp16<->fp32 conversions (the
 * packer uses compiler _Float16 casts), its own manifest reader and
 * its own inverse tile readers written from the DSP tile layouts
 * (628 split scales, 731 contiguous tiles, 670 lo/hi planes). It
 * never calls a writer function.
 *
 * Gates per tensor (poisoned 0xAB reconstruction buffers + write
 * coverage): exact code/scale reconstruction vs native GGUF bytes
 * (628, 731-direct dv/coef bit compares, 670 code+dv compares for all
 * 151936 rows), raw memcmp for 113 norms, zero pad rows, and a
 * per-element float dequant comparison (exact 0 for 628/731; the
 * fp16-dv class tolerance 1e-3*maxref for 670, recorded per tensor).
 *
 * Usage: sc3_validate --gguf F --manifest F --blobs F --expected-sha256 HEX
 *        sc3_validate --selftest-fp16
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <ctype.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

static int vfail(const char *tensor, const char *check, const char *detail) {
    fprintf(stderr, "SC3_VALIDATE_FAIL tensor=%s check=%s detail=%s\n",
            tensor ? tensor : "-", check, detail);
    return 4;
}

/* ---------------- SHA-256 (validator copy) ---------------- */
typedef struct { uint32_t s[8]; uint64_t total; uint8_t block[64]; size_t used; } vsha;
static uint32_t vr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static void vsha_compress(vsha *c, const uint8_t *p) {
    static const uint32_t K[64]={
     0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
     0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
     0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
     0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
     0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
     0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
     0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
     0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
    uint32_t w[64];
    for (int i=0;i<16;i++) w[i]=((uint32_t)p[4*i]<<24)|((uint32_t)p[4*i+1]<<16)|((uint32_t)p[4*i+2]<<8)|p[4*i+3];
    for (int i=16;i<64;i++){
        uint32_t x=w[i-15], y=w[i-2];
        w[i]=w[i-16]+(vr(x,7)^vr(x,18)^(x>>3))+w[i-7]+(vr(y,17)^vr(y,19)^(y>>10));
    }
    uint32_t a=c->s[0],b=c->s[1],cc=c->s[2],d=c->s[3],e=c->s[4],f=c->s[5],g=c->s[6],h=c->s[7];
    for (int i=0;i<64;i++){
        uint32_t t1=h+(vr(e,6)^vr(e,11)^vr(e,25))+((e&f)^(~e&g))+K[i]+w[i];
        uint32_t t2=(vr(a,2)^vr(a,13)^vr(a,22))+((a&b)^(a&cc)^(b&cc));
        h=g;g=f;f=e;e=d+t1;d=cc;cc=b;b=a;a=t1+t2;
    }
    c->s[0]+=a;c->s[1]+=b;c->s[2]+=cc;c->s[3]+=d;c->s[4]+=e;c->s[5]+=f;c->s[6]+=g;c->s[7]+=h;
}
static void vsha_feed(vsha *c, const uint8_t *p, size_t n, int count_it) {
    if (count_it) c->total += n;
    while (n) {
        size_t room=64-c->used; if (room>n) room=n;
        memcpy(c->block+c->used,p,room); c->used+=room; p+=room; n-=room;
        if (c->used==64){ vsha_compress(c,c->block); c->used=0; }
    }
}
static int vsha_file(const char *path, char hex[65]) {
    FILE *f=fopen(path,"rb"); if(!f) return -1;
    vsha c; memset(&c,0,sizeof c);
    c.s[0]=0x6a09e667u;c.s[1]=0xbb67ae85u;c.s[2]=0x3c6ef372u;c.s[3]=0xa54ff53au;
    c.s[4]=0x510e527fu;c.s[5]=0x9b05688cu;c.s[6]=0x1f83d9abu;c.s[7]=0x5be0cd19u;
    uint8_t buf[32768]; size_t got;
    while((got=fread(buf,1,sizeof buf,f))>0) vsha_feed(&c,buf,got,1);
    int bad=ferror(f); fclose(f); if(bad) return -1;
    uint64_t bits=c.total*8u;
    uint8_t one=0x80, zero=0; vsha_feed(&c,&one,1,0);
    while(c.used!=56) vsha_feed(&c,&zero,1,0);
    uint8_t lb[8]; for(int i=0;i<8;i++) lb[i]=(uint8_t)(bits>>(56-8*i));
    memcpy(c.block+c.used,lb,8); vsha_compress(&c,c.block);
    static const char hx[]="0123456789abcdef";
    for(int i=0;i<8;i++) for(int j=0;j<4;j++){ uint8_t by=(uint8_t)(c.s[i]>>(24-8*j)); hex[8*i+2*j]=hx[by>>4]; hex[8*i+2*j+1]=hx[by&15]; }
    hex[64]=0; return 0;
}

/* ---------------- fp16 conversions (validator integer code) ---------------- */
static float v_fp16_to_f32(uint16_t h) {
    uint32_t sign=(uint32_t)(h&0x8000u)<<16;
    int exp=((h>>10)&0x1f);
    uint32_t frac=h&0x3ffu;
    uint32_t bits;
    if (exp==31) bits=sign|(0xffu<<23)|(frac<<13);
    else if (exp==0) {
        if (!frac) return sign? -0.0f:0.0f;
        int e=-14;
        while(!(frac&0x400u)){ frac<<=1; e--; }
        frac&=0x3ffu;
        bits=sign|((uint32_t)(e+127)<<23)|(frac<<13);
    } else bits=sign|((uint32_t)(exp+112)<<23)|(frac<<13);
    float f; memcpy(&f,&bits,4); return f;
}
static uint16_t v_f32_to_fp16_rne(float f) {
    uint32_t x; memcpy(&x,&f,4);
    uint32_t sign=(x>>16)&0x8000u;
    int xf=(int)((x>>23)&0xff);
    int e=xf-112;
    uint32_t m=x&0x7fffffu;
    if (xf==255) {
        if (!m) return (uint16_t)(sign|0x7c00u); /* inf */
        uint32_t p=(m>>13); if(!p) p=1;         /* NaN: keep NaN status/payload top bits */
        return (uint16_t)(sign|0x7c00u|p);
    }
    if (e>=31) return (uint16_t)(sign|0x7c00u);
    if (e<=0) {
        /* subnormal result (or zero): re-bias with implicit leading 1 */
        m|=0x800000u;
        int shift=14-e; /* right shift bringing leading bit to bit10 */
        if (shift>24) return (uint16_t)sign;
        uint32_t res=m>>shift;
        uint32_t rem=m&((1u<<shift)-1u);
        uint32_t halfway=1u<<(shift-1);
        if (rem>halfway || (rem==halfway && (res&1u))) res++;
        return (uint16_t)(sign|res);
    }
    uint32_t res=((uint32_t)e<<10)|(m>>13);
    uint32_t rem=m&0x1fffu;
    if (rem>0x1000u || (rem==0x1000u && (res&1u))) res++;
    return (uint16_t)(sign|res);
}
static uint32_t fbits(float f){uint32_t u;memcpy(&u,&f,4);return u;}
static int selftest_fp16(void) {
    int bad=0;
    /* full 16-bit space round-trip must be the identity */
    for(uint32_t h=0;h<65536;h++){
        float f=v_fp16_to_f32((uint16_t)h);
        uint16_t back=v_f32_to_fp16_rne(f);
        /* NaN payloads may canonicalise in the high mantissa bits only via
           the exp==31 path (frac<<13 preserved), so identity holds too;
           inf sign preserved. Any mismatch is a real bug here. */
        if(back!=(uint16_t)h){ if(bad<3) printf("FP16_FAIL h=0x%04x back=0x%04x\n",h,back); bad++; }
    }
    struct { float in; uint16_t want; } vec[] = {
        {0.0f,0x0000},{-0.0f,0x8000},{1.0f,0x3c00},{-2.0f,0xc000},
        {65504.0f,0x7bff},{1e30f,0x7c00},{-1e30f,0xfc00},
        {6.103515625e-05f,0x0400}, /* 2^-14 smallest normal */
        {5.9604644775390625e-08f,0x0001}, /* 2^-24 smallest subnormal */
        {1.0f+0x1p-12f,0x3c00}, /* quarter step: rounds down */
        {1.0f+0x1p-11f,0x3c00}, /* tie between 0x3c00/0x3c01: to even (down) */
        {1.0f+0x1.8p-10f,0x3c02}, /* 1+3*2^-11: tie 0x3c01/0x3c02, to even (up) */
        {1.0f+0x1p-10f,0x3c01}, /* exact representable step */
    };
    for(size_t i=0;i<sizeof(vec)/sizeof(vec[0]);i++){
        uint16_t got=v_f32_to_fp16_rne(vec[i].in);
        if(got!=vec[i].want){printf("FP16_VEC_FAIL in=%g got=0x%04x want=0x%04x\n",(double)vec[i].in,got,vec[i].want);bad++;}
    }
    printf("SELFTEST_FP16 %s roundtrip65536_bad=%d vectors=%zu\n",bad?"FAIL":"PASS",bad,sizeof(vec)/sizeof(vec[0]));
    return bad?4:0;
}

/* ---------------- GGUF parser over mmap (validator copy) ---------------- */
typedef struct { const uint8_t *b; uint64_t n, pos; } cur_t;
static int cur_need(cur_t *c, uint64_t k){ return ((unsigned __int128)c->pos+k<=c->n)?0:-1; }
static int cur_u32(cur_t *c, uint32_t *v){ if(cur_need(c,4))return -1; *v=(uint32_t)c->b[c->pos]|((uint32_t)c->b[c->pos+1]<<8)|((uint32_t)c->b[c->pos+2]<<16)|((uint32_t)c->b[c->pos+3]<<24); c->pos+=4; return 0; }
static int cur_u64(cur_t *c, uint64_t *v){ if(cur_need(c,8))return -1; uint64_t x=0; for(int i=7;i>=0;i--)x=(x<<8)|c->b[c->pos+i]; c->pos+=8; *v=x; return 0; }
static int cur_str(cur_t *c, char *out, size_t cap){
    uint64_t len; if(cur_u64(c,&len)||len>=cap||cur_need(c,len)) return -1;
    memcpy(out,c->b+c->pos,(size_t)len); c->pos+=len; out[len]=0; return 0;
}
typedef struct {
    char name[160]; uint32_t type_id, ndims; uint64_t dims[4];
    uint64_t nbytes, file_offset;
} vtensor_t;
static int v_traits(uint32_t id, uint64_t *be, uint64_t *bb){
    switch(id){
    case 0:*be=1;*bb=4;return 0; case 2:*be=32;*bb=18;return 0;
    case 3:*be=32;*bb=20;return 0; case 14:*be=256;*bb=210;return 0;
    default:return -1; }
}
static int v_skip_kv(cur_t *c, uint32_t type){
    uint64_t sz=0;
    switch(type){
    case 8:{uint64_t n; if(cur_u64(c,&n)||cur_need(c,n))return -1; c->pos+=n; return 0;}
    case 9:{
        uint32_t et; uint64_t len; if(cur_u32(c,&et)||cur_u64(c,&len))return -1;
        if(et==8){ for(uint64_t i=0;i<len;i++){uint64_t n; if(cur_u64(c,&n)||cur_need(c,n))return -1; c->pos+=n;} return 0; }
        switch(et){case 0:case 1:case 7:sz=1;break;case 2:case 3:sz=2;break;case 4:case 5:case 6:sz=4;break;case 10:case 11:case 12:sz=8;break;default:return -1;}
        unsigned __int128 tot=(unsigned __int128)sz*len; if(tot>UINT64_MAX||cur_need(c,(uint64_t)tot))return -1; c->pos+=(uint64_t)tot; return 0; }
    case 0:case 1:case 7:sz=1;break; case 2:case 3:sz=2;break;
    case 4:case 5:case 6:sz=4;break; case 10:case 11:case 12:sz=8;break;
    default:return -1; }
    if(cur_need(c,sz))return -1;
    c->pos+=sz; return 0;
}
static int v_parse_gguf(const uint8_t *base, uint64_t size, vtensor_t **out, uint64_t *nout,
                        uint64_t *align_out, uint64_t *ds_out, char *err, size_t errcap) {
    cur_t c; c.b=base; c.n=size; c.pos=0;
    *out=NULL; *nout=0;
    if(cur_need(&c,4)||memcmp(base,"GGUF",4)!=0){snprintf(err,errcap,"magic_bad");return -1;}
    c.pos=4;
    uint32_t ver; uint64_t nt=0,nkv=0;
    if(cur_u32(&c,&ver)||ver!=3||cur_u64(&c,&nt)||cur_u64(&c,&nkv)){snprintf(err,errcap,"header_truncated_or_version");return -1;}
    if(nt>100000){snprintf(err,errcap,"tensor_count_implausible %llu",(unsigned long long)nt);return -1;}
    uint64_t alignment=32;
    for(uint64_t i=0;i<nkv;i++){
        char key[512]; uint32_t vt;
        if(cur_str(&c,key,sizeof key)||cur_u32(&c,&vt)){snprintf(err,errcap,"kv_truncated idx=%llu",(unsigned long long)i);return -1;}
        if(strcmp(key,"general.alignment")==0){
            if(vt!=4){snprintf(err,errcap,"alignment_type");return -1;}
            uint32_t av; if(cur_u32(&c,&av)){snprintf(err,errcap,"alignment_truncated");return -1;} alignment=av;
        } else if(v_skip_kv(&c,vt)){snprintf(err,errcap,"kv_skip_failed key=%.40s type=%u",key,vt);return -1;}
    }
    if(!alignment||alignment>65536||(alignment&(alignment-1))){snprintf(err,errcap,"alignment_invalid %llu",(unsigned long long)alignment);return -1;}
    vtensor_t *ts=calloc(nt?nt:1,sizeof *ts); if(!ts){snprintf(err,errcap,"alloc_failed");return -1;}
    *out=ts; *nout=nt;
    for(uint64_t i=0;i<nt;i++){
        vtensor_t *t=&ts[i]; uint32_t nd=0,ty=0; uint64_t off=0;
        if(cur_str(&c,t->name,sizeof t->name)||cur_u32(&c,&nd)){snprintf(err,errcap,"tensor_header_truncated idx=%llu",(unsigned long long)i);return -1;}
        t->ndims=nd;
        if(nd>4){snprintf(err,errcap,"ndims_invalid tensor=%s ndims=%u",t->name,nd);return -1;}
        for(uint32_t d=0;d<nd;d++) if(cur_u64(&c,&t->dims[d])){snprintf(err,errcap,"tensor_dims_truncated tensor=%s",t->name);return -1;}
        if(cur_u32(&c,&ty)||cur_u64(&c,&off)){snprintf(err,errcap,"tensor_tail_truncated tensor=%s",t->name);return -1;}
        t->type_id=ty;
        for(uint64_t j=0;j<i;j++) if(!strcmp(ts[j].name,t->name)){snprintf(err,errcap,"duplicate_name tensor=%s",t->name);return -1;}
        for(uint32_t d=0;d<nd;d++) if(!t->dims[d]||t->dims[d]>0xffffffffull){snprintf(err,errcap,"bad_dim tensor=%s dim=%u val=%llu",t->name,d,(unsigned long long)t->dims[d]);return -1;}
        uint64_t be,bb; if(v_traits(ty,&be,&bb)){snprintf(err,errcap,"unmapped_type tensor=%s type_id=%u",t->name,ty);return -1;}
        unsigned __int128 el=1; for(uint32_t d=0;d<nd;d++) el*=t->dims[d]; if(!nd)el=1;
        if(el>UINT64_MAX){snprintf(err,errcap,"elems_overflow tensor=%s",t->name);return -1;}
        uint64_t elems=(uint64_t)el;
        if(be>1&&(elems%be)){snprintf(err,errcap,"elems_not_multiple_of_block tensor=%s",t->name);return -1;}
        unsigned __int128 nb=(unsigned __int128)(elems/be)*bb;
        if(nb>UINT64_MAX){snprintf(err,errcap,"nbytes_overflow tensor=%s",t->name);return -1;}
        t->nbytes=(uint64_t)nb;
        if(nd==2&&(t->dims[0]%256||t->dims[1]%8)){snprintf(err,errcap,"shape_gate tensor=%s",t->name);return -1;}
        if(off%alignment){snprintf(err,errcap,"offset_alignment tensor=%s",t->name);return -1;}
        if(off>UINT64_MAX-t->nbytes){snprintf(err,errcap,"offset_wrap tensor=%s",t->name);return -1;}
        t->file_offset=off; /* relative until data_start known */
    }
    unsigned __int128 ds=((unsigned __int128)c.pos+alignment-1)/alignment*alignment;
    if(ds>size){snprintf(err,errcap,"data_start_past_eof");return -1;}
    uint64_t data_start=(uint64_t)ds;
    *align_out=alignment; *ds_out=data_start;
    for(uint64_t i=0;i<nt;i++){
        unsigned __int128 fo=(unsigned __int128)data_start+ts[i].file_offset;
        if(fo>UINT64_MAX-ts[i].nbytes){snprintf(err,errcap,"offset_wrap tensor=%s",ts[i].name);return -1;}
        ts[i].file_offset=(uint64_t)fo;
        if(fo+ts[i].nbytes>size){snprintf(err,errcap,"span_past_eof tensor=%s",ts[i].name);return -1;}
    }
    /* overlap/gap/EOF order mirrors the contract: overlap pass first */
    for(uint64_t i=0;i<nt;i++) for(uint64_t j=i+1;j<nt;j++){
        /* O(n^2) on 310 is fine and independent of the packer sorter */
        unsigned __int128 a0=ts[i].file_offset-data_start, a1=a0+ts[i].nbytes;
        unsigned __int128 b0=ts[j].file_offset-data_start, b1=b0+ts[j].nbytes;
        if(a0<b1 && b0<a1){snprintf(err,errcap,"span_overlap tensors=%s,%s",ts[i].name,ts[j].name);return -1;}
    }
    return 0;
}

/* ---------------- manifest reader ---------------- */
static char *read_all(const char *path, size_t *leno){
    FILE *f=fopen(path,"rb"); if(!f)return NULL;
    if(fseek(f,0,SEEK_END)){fclose(f);return NULL;} long sz=ftell(f); if(sz<0){fclose(f);return NULL;}
    rewind(f); char *b=malloc((size_t)sz+1); if(!b){fclose(f);return NULL;}
    if(sz>0&&fread(b,1,(size_t)sz,f)!=(size_t)sz){free(b);fclose(f);return NULL;}
    fclose(f); b[sz]=0; *leno=(size_t)sz; return b;
}
static const char *m_key(const char *o, const char *key){
    char pat[80]; snprintf(pat,sizeof pat,"\"%s\"",key);
    const char *p=strstr(o,pat); if(!p)return NULL; p+=strlen(pat);
    while(*p==' '||*p=='\t'||*p=='\n'||*p=='\r')p++;
    if(*p!=':')return NULL;
    p++;
    while(*p==' '||*p=='\t'||*p=='\n'||*p=='\r')p++;
    return p;
}
static int m_ll(const char *o,const char *k,long long *v){const char*p=m_key(o,k);if(!p)return -1;char*e=NULL;long long x=strtoll(p,&e,10);if(e==p)return -1;*v=x;return 0;}
static int m_ull(const char *o,const char *k,unsigned long long *v){const char*p=m_key(o,k);if(!p)return -1;char*e=NULL;unsigned long long x=strtoull(p,&e,10);if(e==p)return -1;*v=x;return 0;}
static int m_str(const char *o,const char *k,char *out,size_t cap){
    const char*p=m_key(o,k); if(!p||*p!='"')return -1; p++; size_t n=0;
    while(*p&&*p!='"'){char ch=*p++; if(ch=='\\'&&*p){char e2=*p++; ch=(e2=='n')?'\n':(e2=='t')?'\t':(e2=='r')?'\r':e2;} if(n+1>=cap)return -1; out[n++]=ch;}
    if(*p!='"')return -1;
    out[n]=0; return 0;
}
static int m_ull_array(const char *o,const char *k,unsigned long long *vals,int maxn){
    const char*p=m_key(o,k); if(!p||*p!='[')return -1; p++; int n=0;
    while(*p&&*p!=']'){
        while(*p==' '||*p=='\t'||*p=='\n'||*p=='\r'||*p==',')p++;
        if(*p==']')break;
        char*e=NULL; unsigned long long v=strtoull(p,&e,10); if(e==p||n>=maxn)return -1; vals[n++]=v; p=e;
    }
    return n;
}
static char *m_object_after(const char *text,const char *key){
    const char*p=m_key(text,key); if(!p||*p!='{')return NULL;
    const char*start=p; int depth=0,instr=0,esc=0;
    while(*p){char ch=*p; if(instr){if(esc)esc=0;else if(ch=='\\')esc=1;else if(ch=='"')instr=0;}else if(ch=='"')instr=1;else if(ch=='{')depth++;else if(ch=='}'){depth--;if(!depth){p++;break;}} p++;}
    if(depth)return NULL;
    size_t len=(size_t)(p-start); char*cp=malloc(len+1); if(!cp)return NULL; memcpy(cp,start,len); cp[len]=0; return cp;
}
static int m_array_objects(const char *text,const char *key,char ***outs,uint64_t *nouts){
    const char*p=m_key(text,key); if(!p||*p!='[')return -1; p++;
    char **arr=NULL; uint64_t n=0,cap=0;
    while(*p&&*p!=']'){
        if(*p!='{'){p++;continue;}
        const char*start=p; int depth=0,instr=0,esc=0;
        while(*p){char ch=*p; if(instr){if(esc)esc=0;else if(ch=='\\')esc=1;else if(ch=='"')instr=0;}else if(ch=='"')instr=1;else if(ch=='{')depth++;else if(ch=='}'){depth--;if(!depth){p++;break;}} p++;}
        if(depth){for(uint64_t i=0;i<n;i++)free(arr[i]);free(arr);return -1;}
        size_t len=(size_t)(p-start); char*cp=malloc(len+1); if(!cp){for(uint64_t i=0;i<n;i++)free(arr[i]);free(arr);return -1;} memcpy(cp,start,len);cp[len]=0;
        if(n==cap){cap=cap?cap*2:64; char**nb=realloc(arr,cap*sizeof*nb); if(!nb){free(cp);for(uint64_t i=0;i<n;i++)free(arr[i]);free(arr);return -1;} arr=nb;}
        arr[n++]=cp;
    }
    *outs=arr; *nouts=n; return 0;
}
typedef struct {
    char name[160], type[32], mode_pack[32], roles[256];
    long long type_id, layer;
    unsigned long long R,K,ndims,native_off,native_bytes,pack_off,pack_bytes,tb,idx;
    unsigned long long a1_id,a1_off,a3_id,a3_off,r2_id,r2_off;
} mrec_t;

/* ---------------- inverse readers ---------------- */
static uint16_t rd16(const uint8_t *p){return (uint16_t)p[0]|((uint16_t)p[1]<<8);}
static uint32_t rd32f(const uint8_t *p){uint32_t v;memcpy(&v,p,4);return v;}
typedef struct { double maxdiff, maxref; char worst[160]; } fstat_t;
static void fstat_add(fstat_t *s, const char *name, double diff, double refabs){
    if(diff>s->maxdiff){s->maxdiff=diff; snprintf(s->worst,sizeof s->worst,"%s",name);}
    if(refabs>s->maxref) s->maxref=refabs;
}
static int q6k_native_code_val(const uint8_t *blk, int e){
    const int c=e/128, w=e%128, g=w/32, l=w%32;
    const uint8_t *ql=blk+c*64, *qh=blk+128+c*32;
    int lo,hi;
    switch(g){
    case 0: lo=ql[l]&15; hi=(qh[l]>>0)&3; break;
    case 1: lo=ql[l+32]&15; hi=(qh[l]>>2)&3; break;
    case 2: lo=ql[l]>>4; hi=(qh[l]>>4)&3; break;
    default: lo=ql[l+32]>>4; hi=(qh[l]>>6)&3; break;
    }
    return lo|(hi<<4);
}
static int cov_write(uint8_t *rec, uint8_t *cov, uint64_t off, const uint8_t *tmp, uint64_t n){
    for(uint64_t i=0;i<n;i++){ if(cov[off+i]) return -1; cov[off+i]=1; }
    memcpy(rec+off,tmp,n); return 0;
}

static int validate_628(const mrec_t *m, const uint8_t *blob, const uint8_t *native,
                        fstat_t *fs, uint64_t *pad_bytes_out) {
    uint64_t R=m->R, K=m->K, rows_per=R/8, ntiles=(rows_per+31)/32, nkt=K/32;
    uint8_t *rec=malloc(m->native_bytes), *cov=calloc(m->native_bytes,1);
    if(!rec||!cov){free(rec);free(cov);return vfail(m->name,"alloc","628 poison/cov buffer");}
    memset(rec,0xAB,m->native_bytes);
    double tmaxdiff=0,tmaxref=0;
    uint64_t pad_found=0;
    for(uint32_t t=0;t<8;t++) for(uint64_t ti=0;ti<ntiles;ti++) for(uint64_t kt=0;kt<nkt;kt++){
        uint64_t seg=((uint64_t)t*ntiles+ti)*nkt;
        const uint8_t *tilew=blob+seg*576+kt*512;
        const uint8_t *scbase=blob+seg*576+nkt*512+(kt/2)*128;
        for(uint32_t j=0;j<32;j++){
            uint64_t r=(uint64_t)t*rows_per+ti*32+j;
            if(ti*32+j>=rows_per || r>=R){ /* segment-local pad lanes must be zero */
                uint16_t dchk=rd16(scbase+2*(2*j+(int)(kt&1)));
                if(dchk) pad_found++;
                for(int i=0;i<4;i++) for(int jj=0;jj<4;jj++) if(tilew[128*i+4*j+jj]) pad_found++;
                continue;
            }
            uint8_t tmp[18]; memset(tmp,0,sizeof tmp);
            uint16_t dpack=rd16(scbase+2*(2*j+(int)(kt&1)));
            memcpy(tmp,&dpack,2);
            const uint8_t *nblk=native+(r*nkt+kt)*18;
            uint16_t dnat=rd16(nblk);
            float dp=v_fp16_to_f32(dpack), dn=v_fp16_to_f32(dnat);
            for(int i=0;i<4;i++) for(int jj=0;jj<4;jj++){
                int plo=8*i+jj, phi=plo+4;
                int lo=tilew[128*i+4*j+jj]&15, hi=tilew[128*i+4*j+jj]>>4;
                if(plo<16) tmp[2+plo]=(uint8_t)(tmp[2+plo]|lo); else tmp[2+plo-16]=(uint8_t)(tmp[2+plo-16]|(lo<<4));
                if(phi<16) tmp[2+phi]=(uint8_t)(tmp[2+phi]|hi); else tmp[2+phi-16]=(uint8_t)(tmp[2+phi-16]|(hi<<4));
                int qlo_n=(plo<16)?(nblk[2+plo]&15):(nblk[2+plo-16]>>4);
                int qhi_n=(phi<16)?(nblk[2+phi]&15):(nblk[2+phi-16]>>4);
                double vn=(double)(dn*(float)(qlo_n-8)), vp=(double)(dp*(float)(lo-8));
                double d=fabs(vn-vp); if(d>tmaxdiff)tmaxdiff=d; double rf=fabs(vn); if(rf>tmaxref)tmaxref=rf;
                vn=(double)(dn*(float)(qhi_n-8)); vp=(double)(dp*(float)(hi-8));
                d=fabs(vn-vp); if(d>tmaxdiff)tmaxdiff=d; rf=fabs(vn); if(rf>tmaxref)tmaxref=rf;
            }
            if(cov_write(rec,cov,(r*nkt+kt)*18,tmp,18)){free(rec);free(cov);return vfail(m->name,"coverage_duplicate","628");}
        }
    }
    int rc=0;
    if(memcmp(rec,native,m->native_bytes)!=0) rc=vfail(m->name,"bytes_memcmp_628","reconstructed Q4_0 blocks differ from native");
    else for(uint64_t i=0;i<m->native_bytes;i++) if(!cov[i]){rc=vfail(m->name,"coverage_hole","628 poison byte left");break;}
    if(pad_found) { if(!rc) rc=vfail(m->name,"pad_rows_nonzero","628"); }
    if(!rc && tmaxdiff!=0.0) rc=vfail(m->name,"float_dequant_628","exact-code gate implies zero float diff");
    if(!rc){ fstat_add(fs,"628",tmaxdiff,tmaxref); *pad_bytes_out+=pad_found; }
    free(rec); free(cov);
    return rc;
}
static int validate_731(const mrec_t *m, const uint8_t *blob, const uint8_t *native,
                        fstat_t *fs, uint64_t *pad_bytes_out) {
    uint64_t R=m->R, K=m->K, rows_per=R/8, ntiles=(rows_per+31)/32, nkt=K/32;
    uint8_t *rec=malloc(m->native_bytes), *cov=calloc(m->native_bytes,1);
    if(!rec||!cov){free(rec);free(cov);return vfail(m->name,"alloc","731 poison/cov buffer");}
    memset(rec,0xAB,m->native_bytes);
    double tmaxdiff=0,tmaxref=0; uint64_t pad_found=0;
    for(uint32_t t=0;t<8;t++) for(uint64_t ti=0;ti<ntiles;ti++) for(uint64_t kt=0;kt<nkt;kt++){
        const uint8_t *tile=blob+(((uint64_t)t*ntiles+ti)*nkt+kt)*768;
        for(uint32_t j=0;j<32;j++){
            uint64_t r=(uint64_t)t*rows_per+ti*32+j;
            if(ti*32+j>=rows_per || r>=R){ /* segment-local pad lanes must be zero */
                for(int b=0;b<4;b++){ if(tile[512+j*4+b])pad_found++; if(tile[640+j*4+b])pad_found++; }
                for(int i=0;i<4;i++) for(int jj=0;jj<4;jj++) if(tile[128*i+4*j+jj])pad_found++;
                continue;
            }
            const uint8_t *nblk=native+(r*nkt+kt)*20;
            uint16_t dnat=rd16(nblk), mnat=rd16(nblk+2);
            uint32_t dvb=rd32f(tile+512+j*4), cfb=rd32f(tile+640+j*4);
            float dvf,cf; memcpy(&dvf,&dvb,4); memcpy(&cf,&cfb,4);
            if(dvb!=fbits(v_fp16_to_f32(dnat))||cfb!=fbits(v_fp16_to_f32(mnat))){
                free(rec);free(cov);
                char det[128]; snprintf(det,sizeof det,"dv/coef bit mismatch row=%llu kt=%llu",(unsigned long long)r,(unsigned long long)kt);
                return vfail(m->name,"dv_coef_bits_731",det);
            }
            uint8_t tmp[20]; memset(tmp,0,sizeof tmp);
            uint16_t dp=v_f32_to_fp16_rne(dvf), mp=v_f32_to_fp16_rne(cf);
            memcpy(tmp,&dp,2); memcpy(tmp+2,&mp,2);
            float dn=v_fp16_to_f32(dnat), mn=v_fp16_to_f32(mnat);
            for(int i=0;i<4;i++) for(int jj=0;jj<4;jj++){
                int plo=8*i+jj, phi=plo+4;
                int lo=tile[128*i+4*j+jj]&15, hi=tile[128*i+4*j+jj]>>4;
                if(plo<16) tmp[4+plo]=(uint8_t)(tmp[4+plo]|lo); else tmp[4+plo-16]=(uint8_t)(tmp[4+plo-16]|(lo<<4));
                if(phi<16) tmp[4+phi]=(uint8_t)(tmp[4+phi]|hi); else tmp[4+phi-16]=(uint8_t)(tmp[4+phi-16]|(hi<<4));
                int qlo_n=(plo<16)?(nblk[4+plo]&15):(nblk[4+plo-16]>>4);
                int qhi_n=(phi<16)?(nblk[4+phi]&15):(nblk[4+phi-16]>>4);
                double vn=(double)(dn*(float)qlo_n+mn), vp=(double)(dvf*(float)lo+cf);
                double d=fabs(vn-vp); if(d>tmaxdiff)tmaxdiff=d; double rf=fabs(vn); if(rf>tmaxref)tmaxref=rf;
                vn=(double)(dn*(float)qhi_n+mn); vp=(double)(dvf*(float)hi+cf);
                d=fabs(vn-vp); if(d>tmaxdiff)tmaxdiff=d; rf=fabs(vn); if(rf>tmaxref)tmaxref=rf;
            }
            if(cov_write(rec,cov,(r*nkt+kt)*20,tmp,20)){free(rec);free(cov);return vfail(m->name,"coverage_duplicate","731");}
        }
    }
    int rc=0;
    if(memcmp(rec,native,m->native_bytes)!=0) rc=vfail(m->name,"bytes_memcmp_731","reconstructed Q4_1 blocks differ");
    else for(uint64_t i=0;i<m->native_bytes;i++) if(!cov[i]){rc=vfail(m->name,"coverage_hole","731");break;}
    if(pad_found&&!rc) rc=vfail(m->name,"pad_rows_nonzero","731");
    if(!rc&&tmaxdiff!=0.0) rc=vfail(m->name,"float_dequant_731","nonzero float diff");
    if(!rc){fstat_add(fs,"731",tmaxdiff,tmaxref); *pad_bytes_out+=pad_found;}
    free(rec);free(cov); return rc;
}
static int validate_670(const mrec_t *m, const uint8_t *blob, const uint8_t *native,
                        fstat_t *fs, uint64_t *pad_bytes_out) {
    uint64_t R=m->R, K=m->K, rows_per=R/8, ntiles=(rows_per+31)/32, nkt=K/32, nb=K/256;
    double tmaxdiff=0,tmaxref=0; uint64_t pad_found=0, elems=0, dvchecks=0, codebad=0, dvbad=0;
    for(uint32_t t=0;t<8;t++) for(uint64_t ti=0;ti<ntiles;ti++) for(uint64_t kt=0;kt<nkt;kt++){
        const uint8_t *tile=blob+(((uint64_t)t*ntiles+ti)*nkt+kt)*896;
        uint64_t b256=kt/8; int sb=(int)(kt%8), si=sb*2;
        for(uint32_t j=0;j<32;j++){
            uint64_t r=(uint64_t)t*rows_per+ti*32+j;
            if(ti*32+j>=rows_per || r>=R){ /* segment-local pad lanes must be zero */
                if(rd16(tile+768+j*2))pad_found++;
                if(rd16(tile+768+64+j*2))pad_found++;
                for(int lk=0;lk<32;lk++){
                    int g=lk>>2, pos=(int)(j*4+(lk&3));
                    if(tile[(g>>1)*128+pos])pad_found++;
                    if(tile[512+(g>>2)*128+pos])pad_found++;
                }
                continue;
            }
            const uint8_t *nblk=native+(r*nb+b256)*210;
            uint16_t dnat=rd16(nblk+208);
            float df=v_fp16_to_f32(dnat);
            int8_t sc0=(int8_t)nblk[192+si], sc1=(int8_t)nblk[192+si+1];
            uint16_t dv0=rd16(tile+768+j*2), dv1=rd16(tile+768+64+j*2);
            uint16_t e0=v_f32_to_fp16_rne(df*(float)sc0), e1=v_f32_to_fp16_rne(df*(float)sc1);
            dvchecks+=2;
            if(dv0!=e0||dv1!=e1){ if(!dvbad)fprintf(stderr,"670 drain dv mismatch row=%llu kt=%llu dv0=%04x/%04x dv1=%04x/%04x\n",(unsigned long long)r,(unsigned long long)kt,dv0,e0,dv1,e1); dvbad++; }
            float dv0f=v_fp16_to_f32(dv0), dv1f=v_fp16_to_f32(dv1);
            float dn0=df*(float)sc0, dn1=df*(float)sc1;
            for(int lk=0;lk<32;lk++){
                int g=lk>>2, pos=(int)(j*4+(lk&3));
                int lo=(tile[(g>>1)*128+pos]>>((g&1)*4))&15;
                int hi=(tile[512+(g>>2)*128+pos]>>((g&3)*2))&3;
                int qp=lo|(hi<<4);
                int qn=q6k_native_code_val(nblk, sb*32+lk);
                if(qp!=qn){ if(!codebad)fprintf(stderr,"670 code mismatch row=%llu col=%d pack=%d native=%d\n",(unsigned long long)r,sb*32+lk,qp,qn); codebad++; }
                int half1=(lk>=16);
                double vn=(double)((half1?dn1:dn0)*(float)(qn-32));
                double vp=(double)((half1?dv1f:dv0f)*(float)(qp-32));
                double d=fabs(vn-vp); if(d>tmaxdiff)tmaxdiff=d; double rf=fabs(vn); if(rf>tmaxref)tmaxref=rf;
                elems++;
            }
        }
    }
    if(codebad) return vfail(m->name,"codes_670_exact","code mismatches present (first above)");
    if(dvbad) return vfail(m->name,"dv_bits_670_rne","dv mismatches present (first above)");
    if(elems!=R*K){ char det[160]; snprintf(det,sizeof det,"elems=%llu R*K=%llu R=%llu K=%llu rows_per=%llu ntiles=%llu nkt=%llu",(unsigned long long)elems,(unsigned long long)(R*K),(unsigned long long)R,(unsigned long long)K,(unsigned long long)rows_per,(unsigned long long)ntiles,(unsigned long long)nkt); return vfail(m->name,"coverage_670",det); }
    if(pad_found) return vfail(m->name,"pad_rows_nonzero_670","pad tiles nonzero");
    /* fp16 rounding class tolerance (secondary evidence; exact code/dv
       gates above are primary). Recorded numbers go to the PASS line. */
    if(tmaxref>0 && tmaxdiff > 1e-3*tmaxref){
        char det[160]; snprintf(det,sizeof det,"maxdiff=%g maxref=%g tol=%g",tmaxdiff,tmaxref,1e-3*tmaxref);
        return vfail(m->name,"float_dequant_670_tol",det);
    }
    fstat_add(fs,"670",tmaxdiff,tmaxref);
    *pad_bytes_out+=pad_found;
    printf("V_670_DETAIL name=%s elements=%llu dv_checks=%llu maxdiff=%.9g maxref=%.9g tol_ratio=%.4g\n",
           m->name,(unsigned long long)elems,(unsigned long long)dvchecks,tmaxdiff,tmaxref,tmaxref? tmaxdiff/tmaxref:0.0);
    return 0;
}
static int validate_raw(const mrec_t *m, const uint8_t *blob, const uint8_t *native){
    if(m->tb!=0) return vfail(m->name,"raw_tb","RAW_1D tensor sized by blob formula (tb!=0)");
    if(m->pack_bytes!=m->native_bytes) return vfail(m->name,"raw_size","RAW pack bytes != native bytes");
    uint8_t *rec=malloc(m->native_bytes?m->native_bytes:1);
    if(!rec) return vfail(m->name,"alloc","raw poison buffer");
    memset(rec,0xAB,m->native_bytes);
    memcpy(rec,blob,m->native_bytes);
    int rc = memcmp(rec,native,m->native_bytes)? vfail(m->name,"bytes_memcmp_raw","norm bytes differ") : 0;
    free(rec); return rc;
}

int main(int argc, char **argv){
    const char *gguf_path=NULL,*manifest_path=NULL,*blobs_path=NULL,*expected_sha=NULL;
    for(int i=1;i<argc;i++){
        if(!strcmp(argv[i],"--gguf")&&i+1<argc)gguf_path=argv[++i];
        else if(!strcmp(argv[i],"--manifest")&&i+1<argc)manifest_path=argv[++i];
        else if(!strcmp(argv[i],"--blobs")&&i+1<argc)blobs_path=argv[++i];
        else if(!strcmp(argv[i],"--expected-sha256")&&i+1<argc)expected_sha=argv[++i];
        else if(!strcmp(argv[i],"--selftest-fp16")) return selftest_fp16();
        else {fprintf(stderr,"SC3_VALIDATE_FAIL usage arg=%s\n",argv[i]); return 2;}
    }
    if(!gguf_path||!manifest_path||!blobs_path||!expected_sha){fprintf(stderr,"SC3_VALIDATE_FAIL usage_missing\n");return 2;}
    char exp_lc[65]; if(strlen(expected_sha)!=64){fprintf(stderr,"SC3_VALIDATE_FAIL sha_len\n");return 2;}
    for(int i=0;i<64;i++){ if(!isxdigit((unsigned char)expected_sha[i])){fprintf(stderr,"SC3_VALIDATE_FAIL sha_hex\n");return 2;} exp_lc[i]=(char)tolower((unsigned char)expected_sha[i]); } exp_lc[64]=0;
    char actual_sha[65];
    if(vsha_file(gguf_path,actual_sha)||strcmp(actual_sha,exp_lc)!=0){
        fprintf(stderr,"SC3_VALIDATE_FAIL check=sha256_mismatch actual=%s expected=%s\n",actual_sha,exp_lc); return 4;
    }
    /* mmap gguf + blobs */
    int gfd=open(gguf_path,O_RDONLY), bfd=open(blobs_path,O_RDONLY);
    if(gfd<0||bfd<0){fprintf(stderr,"SC3_VALIDATE_FAIL open_inputs\n");return 4;}
    struct stat gst,bst;
    if(fstat(gfd,&gst)||fstat(bfd,&bst)){fprintf(stderr,"SC3_VALIDATE_FAIL stat_inputs\n");return 4;}
    if((uint64_t)bst.st_size!=1072795648ull){
        fprintf(stderr,"SC3_VALIDATE_FAIL check=pack_size size=%lld expected=1072795648\n",(long long)bst.st_size); return 4;
    }
    const uint8_t *gmap=mmap(NULL,(size_t)gst.st_size,PROT_READ,MAP_PRIVATE,gfd,0);
    const uint8_t *bmap=mmap(NULL,(size_t)bst.st_size,PROT_READ,MAP_PRIVATE,bfd,0);
    if(gmap==MAP_FAILED||bmap==MAP_FAILED){fprintf(stderr,"SC3_VALIDATE_FAIL mmap_inputs\n");return 4;}
    vtensor_t *vts=NULL; uint64_t nv=0,valign=0,vds=0; char err[512];
    if(v_parse_gguf(gmap,(uint64_t)gst.st_size,&vts,&nv,&valign,&vds,err,sizeof err)){
        int rc=vfail("-",err,"validator gguf parse (mmap) refused"); return rc;
    }
   (void)valign; (void)vds;
    size_t mlen=0; char *mtext=read_all(manifest_path,&mlen); (void)mlen;
    if(!mtext){fprintf(stderr,"SC3_VALIDATE_FAIL manifest_unreadable\n");return 4;}
    /* gguf sha recorded in manifest must match computed */
    char *gobj=m_object_after(mtext,"gguf");
    char msha[65]="";
    if(!gobj||m_str(gobj,"sha256",msha,sizeof msha)||strcmp(msha,actual_sha)!=0){
        return vfail("manifest","gguf_sha_record","manifest gguf.sha256 != computed gguf sha256");
    }
    free(gobj);
    char **objs=NULL; uint64_t nobj=0;
    if(m_array_objects(mtext,"tensors",&objs,&nobj)){fprintf(stderr,"SC3_VALIDATE_FAIL manifest_tensors_parse\n");return 4;}
    if(nobj!=310||nv!=310){fprintf(stderr,"SC3_VALIDATE_FAIL check=counts manifest=%llu gguf=%llu expected=310\n",(unsigned long long)nobj,(unsigned long long)nv);return 4;}
    mrec_t *recs=calloc(nobj,sizeof *recs);
    if(!recs){fprintf(stderr,"SC3_VALIDATE_FAIL alloc_manifest\n");return 4;}
    for(uint64_t i=0;i<nobj;i++){
        mrec_t *r=&recs[i];
        if(m_str(objs[i],"name",r->name,sizeof r->name)||m_str(objs[i],"type",r->type,sizeof r->type)||
           m_str(objs[i],"mode_pack",r->mode_pack,sizeof r->mode_pack)||m_str(objs[i],"role_flags",r->roles,sizeof r->roles)||
           m_ll(objs[i],"type_id",&r->type_id)||m_ll(objs[i],"layer",&r->layer)||
           m_ull(objs[i],"R",&r->R)||m_ull(objs[i],"K",&r->K)||m_ull(objs[i],"ndims",&r->ndims)||
           m_ull(objs[i],"native_file_offset",&r->native_off)||m_ull(objs[i],"native_nbytes",&r->native_bytes)||
           m_ull(objs[i],"pack_offset",&r->pack_off)||m_ull(objs[i],"pack_nbytes",&r->pack_bytes)||
           m_ull(objs[i],"tb",&r->tb)||m_ull(objs[i],"idx",&r->idx)||
           m_ull(objs[i],"arena_id_1gib",&r->a1_id)||m_ull(objs[i],"off_in_arena_1gib",&r->a1_off)||
           m_ull(objs[i],"arena_id_512mib",&r->a3_id)||m_ull(objs[i],"off_in_arena_512mib",&r->a3_off)||
           m_ull(objs[i],"arena_id_2x512_relocated",&r->r2_id)||m_ull(objs[i],"off_in_arena_2x512_relocated",&r->r2_off)){
            fprintf(stderr,"SC3_VALIDATE_FAIL manifest_record_parse idx=%llu\n",(unsigned long long)i); return 4;
        }
    }
    for(uint64_t i=0;i<nobj;i++)free(objs[i]);
    free(objs);
    /* pinned counts / names / offsets (validator literals) */
    uint64_t c628=0,c731=0,c670=0,craw=0,alias=0;
    uint64_t H=131072, cursor=0,totalpad=0;
    uint64_t a3sum[3]={0,0,0}, r2sum[2]={0,0}, a3off[3]={0,0,0}, r2off[2]={0,0};
    fstat_t fs628={0},fs731={0},fs670={0};
    uint64_t pad_nonzero_total=0;
    long long prev_layer=-1000000; unsigned long long prev_idx=0; int have_prev=0;
    for(uint64_t i=0;i<nobj;i++){
        mrec_t *m=&recs[i];
        /* find native tensor */
        vtensor_t *vt=NULL; for(uint64_t j=0;j<nv;j++) if(!strcmp(vts[j].name,m->name)){vt=&vts[j];break;}
        if(!vt) return vfail(m->name,"manifest_name_in_gguf","absent from validator gguf parse");
        if(m->native_off!=vt->file_offset||m->native_bytes!=vt->nbytes||m->type_id!=(long long)vt->type_id||m->ndims!=vt->ndims)
            return vfail(m->name,"manifest_vs_gguf","native offset/bytes/type mismatch");
        if(vt->ndims==2&&(m->R!=vt->dims[1]||m->K!=vt->dims[0]))
            return vfail(m->name,"manifest_dims","R/K mismatch vs gguf dims");
        if(strstr(m->roles,"EMBED_GATHER_ALIAS")) alias++;
        if(!strcmp(m->mode_pack,"628")){c628++; if(m->type_id!=2||m->tb!=576) return vfail(m->name,"mode628_assert","type/tb");}
        else if(!strcmp(m->mode_pack,"731")){c731++; if(m->type_id!=3||m->tb!=768) return vfail(m->name,"mode731_assert","type/tb");
            if(strcmp(m->name,"blk.0.ffn_down.weight")&&strcmp(m->name,"blk.1.ffn_down.weight")&&strcmp(m->name,"blk.2.ffn_down.weight"))
                return vfail(m->name,"mode731_name","Q4_1 down name not in pinned set");}
        else if(!strcmp(m->mode_pack,"670")){c670++; if(m->type_id!=14||m->tb!=896||strcmp(m->name,"token_embd.weight")) return vfail(m->name,"mode670_assert","type/tb/name");}
        else if(!strcmp(m->mode_pack,"RAW_1D")){craw++; if(m->type_id!=0||!(vt->ndims==1)) return vfail(m->name,"raw_assert","F32 1D only");}
        else return vfail(m->name,"mode_pack_unknown",m->mode_pack);
        if(!strcmp(m->name,"output.weight")) return vfail(m->name,"output_weight_present","tied file must have none");
        if(have_prev){
            if(m->layer<prev_layer) return vfail(m->name,"pack_order","layer order decreased");
            if(m->layer==prev_layer && m->idx<=prev_idx) return vfail(m->name,"pack_order","stable idx order violated");
        }
        prev_layer=m->layer; prev_idx=m->idx; have_prev=1;
        uint64_t aligned=(cursor+127)/128*128;
        if(m->pack_off<aligned||m->pack_off>aligned) return vfail(m->name,"pack_offset_gap","pack offsets are not contiguous align128");
        totalpad+=m->pack_off-cursor;
        for(uint64_t k=cursor;k<m->pack_off;k++) if(bmap[k]) return vfail(m->name,"align_pad_nonzero","gap byte nonzero");
        cursor=m->pack_off+m->pack_bytes;
        if(cursor>1072795648ull) return vfail(m->name,"pack_bounds","pack span past pack size");
        /* arena fields */
        if(m->a1_id!=0||m->a1_off!=H+m->pack_off) return vfail(m->name,"arena1_field","1GiB arena id/off mismatch");
        int a3id=(m->layer<=8)?0:(m->layer<=26)?1:2;
        if(m->a3_id!=(unsigned long long)a3id||m->a3_off!=H+a3off[a3id]) return vfail(m->name,"arena512x3_field","id/off mismatch vs recomputed plan");
        a3off[a3id]+=m->pack_bytes; a3sum[a3id]+=m->pack_bytes;
        int is_reloc0 = (!strcmp(m->name,"token_embd.weight")) ||
            (m->layer>=0&&m->layer<=8&&strcmp(m->mode_pack,"RAW_1D")!=0) ||
            (!strcmp(m->name,"blk.9.attn_k.weight")||!strcmp(m->name,"blk.9.attn_v.weight"));
        int r2id=is_reloc0?0:1;
        if(m->r2_id!=(unsigned long long)r2id||m->r2_off!=H+r2off[r2id]) return vfail(m->name,"arena2x512_reloc_field","id/off mismatch vs recomputed relocated rule");
        r2off[r2id]+=m->pack_bytes; r2sum[r2id]+=m->pack_bytes;
    }
    if(c628!=193||c731!=3||c670!=1||craw!=113||alias!=1||cursor!=1072795648ull||totalpad!=0)
        return vfail("manifest","pinned_counts", "mode counts / tied alias / total / pad differ from pinned literals");
    if(a3sum[0]!=534537216ull||a3sum[1]!=509921280ull||a3sum[2]!=28337152ull)
        return vfail("manifest","arena512x3_sums","SS10.3 table mismatch");
    if(r2sum[0]!=536739840ull||r2sum[1]!=536055808ull)
        return vfail("manifest","arena2x512_reloc_sums","SS11.1 table mismatch");
    {   /* strict 2x512 scan from manifest order + proof numbers */
        uint64_t hs[4]={0,4096,65536,131072};
        for(int k=0;k<4;k++){
            unsigned __int128 tot=0; for(uint64_t i=0;i<nobj;i++)tot+=recs[i].pack_bytes;
            unsigned __int128 pref=0; uint64_t feas=0;
            for(uint64_t b=0;b<=nobj;b++){
                if(pref+hs[k]<=536870912ull && (tot-pref)<=536870912ull) feas++;
                if(b<nobj)pref+=recs[b].pack_bytes;
            }
            if(feas) return vfail("manifest","strict2_scan","feasible strict 2x512 boundary found (SS10.1 says none)");
        }
        unsigned __int128 cum8=0,pref=0; unsigned long long after_norm=0,after_out=0;
        for(uint64_t i=0;i<nobj;i++){
            pref+=recs[i].pack_bytes;
            if(recs[i].layer<=8) cum8=pref;
            if(!strcmp(recs[i].name,"blk.9.attn_norm.weight")) after_norm=(unsigned long long)pref;
            if(!strcmp(recs[i].name,"blk.9.attn_output.weight")) after_out=(unsigned long long)pref;
        }
        if((uint64_t)cum8!=534537216ull||after_norm-(uint64_t)cum8!=1188352ull||after_out-(uint64_t)cum8!=3547648ull)
            return vfail("manifest","strict2_proof_numbers","blk8/blk9 prefix literals mismatch");
    }
    /* arena header records in manifest must match recomputed literals */
    {
        char *o1=m_object_after(mtext,"plan_1gib_1arena");
        unsigned long long v=0; long long sv=0;
        if(!o1||m_ull(o1,"total_bytes",&v)||v!=1072926720ull||m_ull(o1,"margin_bytes",&v)||v!=815104ull)
            return vfail("manifest","plan1gib_record","total/margin literal mismatch");
        free(o1);
        char *o3=m_object_after(mtext,"plan_512mib_3arena");
        unsigned long long arr[3];
        if(!o3||m_ull_array(o3,"arena_blobs_bytes",arr,3)!=3||arr[0]!=534537216ull||arr[1]!=509921280ull||arr[2]!=28337152ull)
            return vfail("manifest","plan512x3_record","blobs literal mismatch");
        if(m_ull_array(o3,"arena_margin_bytes",arr,3)!=3||arr[0]!=2202624ull||arr[1]!=26818560ull||arr[2]!=508402688ull)
            return vfail("manifest","plan512x3_margins","margin literal mismatch");
        free(o3);
        char *os=m_object_after(mtext,"plan_2x512mib_strict");
        if(!os||m_ull(os,"feasible_count_h131072",&v)||v!=0)
            return vfail("manifest","plan_strict2_record","feasible count literal mismatch");
        free(os);
        char *or2=m_object_after(mtext,"plan_2x512mib_relocated");
        if(!or2||m_ull_array(or2,"arena_margin_bytes",arr,3)!=2||arr[0]!=0||arr[1]!=684032ull)
            return vfail("manifest","plan_reloc_record","margin literals mismatch");
        free(or2);
        (void)sv;
    }
    /* per-tensor exact gates */
    for(uint64_t i=0;i<nobj;i++){
        mrec_t *m=&recs[i];
        vtensor_t *vt=NULL; for(uint64_t j=0;j<nv;j++) if(!strcmp(vts[j].name,m->name)){vt=&vts[j];break;}
        const uint8_t *blob=bmap+m->pack_off;
        const uint8_t *native=gmap+vt->file_offset;
        int rc=0;
        if(!strcmp(m->mode_pack,"628")) rc=validate_628(m,blob,native,&fs628,&pad_nonzero_total);
        else if(!strcmp(m->mode_pack,"731")) rc=validate_731(m,blob,native,&fs731,&pad_nonzero_total);
        else if(!strcmp(m->mode_pack,"670")) rc=validate_670(m,blob,native,&fs670,&pad_nonzero_total);
        else if(!strcmp(m->mode_pack,"RAW_1D")) rc=validate_raw(m,blob,native);
        if(rc) return rc;
        printf("V_TENSOR_OK idx=%llu name=%s mode=%s pack_off=%llu pack_bytes=%llu\n",
               m->idx,m->name,m->mode_pack,m->pack_off,m->pack_bytes);
        fflush(stdout);
    }
    printf("SC3_VALIDATE_OK tensors=310 pack_bytes=1072795648 gguf_sha256=%s alias_count=1\n",actual_sha);
    printf("SC3_VALIDATE_FLOAT 628_maxdiff=%.9g 731_maxdiff=%.9g 670_maxdiff=%.9g 670_maxref=%.9g 670_tol=1e-3*maxref\n",
           fs628.maxdiff,fs731.maxdiff,fs670.maxdiff,fs670.maxref);
    printf("SC3_VALIDATE_ARENAS 1gib_total=1072926720 margin=815104 512x3_blobs=%llu,%llu,%llu reloc_blobs=%llu,%llu strict2_feasible=0\n",
           (unsigned long long)a3sum[0],(unsigned long long)a3sum[1],(unsigned long long)a3sum[2],
           (unsigned long long)r2sum[0],(unsigned long long)r2sum[1]);
    munmap((void*)bmap,(size_t)bst.st_size); munmap((void*)gmap,(size_t)gst.st_size);
    return 0;
}
