/* S-C3 Phase 1 pack driver (host-only).
 * Usage: sc3_pack --gguf F --census-json F --out-dir ABSENT_DIR
 *        --expected-sha256 HEX [--q41-mode 731]
 * Test hooks: --tb-for-mode N | --selftest-sizing | --selftest-shape
 * Writes <out>/blobs.bin (via .tmp + rename, only on full pass) and
 * <out>/manifest.json. Refuses a pre-existing out-dir. Q4_1 pack mode
 * is pinned to 731 (static coef); a 682 request is a hard refusal. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <ctype.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <errno.h>
#include "sc3_repack.h"
#include "sc2_loader.h"
#include "sc2_writers.h" /* read-only reuse of the 628 writer (sc2_write_blob_628) */

static const char *CLAIM_BOUNDARY =
 "Host repack of the pinned Qwen3-1.7B Q4_0 GGUF into an arena-agnostic pack, verified all-byte/all-element on the host against independent inverse readers. This does not establish DELAYED (or any) arena registration/mapping/residency, mixed-mode graph consumption, token parity, or any tok/s, efficiency, accuracy, or default-mode claim. A0 remains open; no formal gate is waived; m2/ and all shipped defaults are unchanged.";

static void json_escape(FILE *f, const char *s) {
    for (; *s; s++) {
        unsigned char c=(unsigned char)*s;
        if (c=='"'||c=='\\') fprintf(f,"\\%c",c);
        else if (c=='\n') fputs("\\n",f);
        else if (c=='\r') fputs("\\r",f);
        else if (c=='\t') fputs("\\t",f);
        else if (c<32) fprintf(f,"\\u%04x",c);
        else fputc(c,f);
    }
}
static int path_exists(const char *p) { struct stat st; return stat(p,&st)==0; }
static int write_all_at(int fd, const uint8_t *buf, uint64_t n, uint64_t off) {
    uint64_t done=0;
    while (done<n) {
        ssize_t k=pwrite(fd,buf+done,(size_t)(n-done),(off_t)(off+done));
        if (k<=0) return -1;
        done+=(uint64_t)k;
    }
    return 0;
}
static int read_full_at(int fd, uint8_t *buf, uint64_t n, uint64_t off) {
    uint64_t done=0;
    while (done<n) {
        ssize_t k=pread(fd,buf+done,(size_t)(n-done),(off_t)(off+done));
        if (k<=0) return -1;
        done+=(uint64_t)k;
    }
    return 0;
}

/* ---------- census JSON scanner (purpose-built, loud on shape) ---------- */
typedef struct {
    char name[160]; char type[32];
    long long type_id, shard, idx;
    uint64_t dims[4]; int ndims;
    unsigned long long nbytes, file_offset;
} census_rec_t;
static const char *json_key_pos(const char *obj, const char *key) {
    char pat[64]; snprintf(pat,sizeof pat,"\"%s\"",key);
    const char *p=strstr(obj,pat); if (!p) return NULL;
    p+=strlen(pat);
    while (*p==' '||*p=='\t'||*p=='\n'||*p=='\r') p++;
    if (*p!=':') return NULL;
    p++;
    while (*p==' '||*p=='\t'||*p=='\n'||*p=='\r') p++;
    return p;
}
static int json_get_ll(const char *obj, const char *key, long long *out) {
    const char *p=json_key_pos(obj,key); if (!p) return -1;
    char *end=NULL; long long v=strtoll(p,&end,10);
    if (end==p) return -1;
    *out=v; return 0;
}
static int json_get_ull(const char *obj, const char *key, unsigned long long *out) {
    const char *p=json_key_pos(obj,key); if (!p) return -1;
    char *end=NULL; unsigned long long v=strtoull(p,&end,10);
    if (end==p) return -1;
    *out=v; return 0;
}
static int json_get_str(const char *obj, const char *key, char *out, size_t cap) {
    const char *p=json_key_pos(obj,key); if (!p||*p!='"') return -1; p++;
    size_t n=0;
    while (*p && *p!='"') {
        char c=*p++;
        if (c=='\\' && *p) { char e=*p++; c=(e=='n')?'\n':(e=='t')?'\t':(e=='r')?'\r':e; }
        if (n+1>=cap) return -1;
        out[n++]=c;
    }
    if (*p!='"') return -1;
    out[n]=0; return 0;
}
static int json_get_dims(const char *obj, uint64_t *dims, int *ndims) {
    const char *p=json_key_pos(obj,"dims"); if (!p||*p!='[') return -1; p++;
    int n=0;
    while (*p && *p!=']') {
        while (*p==' '||*p=='\t'||*p=='\n'||*p=='\r') p++;
        if (*p==']') break;
        char *end=NULL; unsigned long long v=strtoull(p,&end,10);
        if (end==p||n>=4) return -1;
        dims[n++]=v; p=end;
        while (*p==' '||*p=='\t'||*p=='\n'||*p=='\r'||*p==',') p++;
    }
    *ndims=n; return 0;
}
/* extract top-level objects of the array following "key" ; returns count or -1 */
static int json_array_objects(const char *text, const char *key, char ***out_objs, uint64_t *out_n) {
    const char *arr=json_key_pos(text,key); if (!arr||*arr!='[') return -1; arr++;
    char **objs=NULL; uint64_t n=0, cap=0;
    const char *p=arr;
    while (*p && *p!=']') {
        if (*p!='{') { p++; continue; }
        const char *start=p; int depth=0; int instr=0, esc=0;
        while (*p) {
            char c=*p;
            if (instr) { if (esc) esc=0; else if (c=='\\') esc=1; else if (c=='"') instr=0; }
            else if (c=='"') instr=1;
            else if (c=='{') depth++;
            else if (c=='}') { depth--; if (depth==0) { p++; break; } }
            p++;
        }
        if (depth!=0) { for(uint64_t i=0;i<n;i++) free(objs[i]); free(objs); return -1; }
        size_t len=(size_t)(p-start);
        char *copy=malloc(len+1); if(!copy){for(uint64_t i=0;i<n;i++)free(objs[i]);free(objs);return -1;}
        memcpy(copy,start,len); copy[len]=0;
        if (n==cap) { cap=cap?cap*2:64; char **nb=realloc(objs,cap*sizeof *nb); if(!nb){free(copy);for(uint64_t i=0;i<n;i++)free(objs[i]);free(objs);return -1;} objs=nb; }
        objs[n++]=copy;
    }
    *out_objs=objs; *out_n=n; return 0;
}
static char *read_whole_file(const char *path, size_t *len_out) {
    FILE *f=fopen(path,"rb"); if(!f) return NULL;
    if (fseek(f,0,SEEK_END)!=0) { fclose(f); return NULL; }
    long sz=ftell(f); if (sz<0||sz>(64L<<20)) { fclose(f); return NULL; }
    rewind(f);
    char *buf=malloc((size_t)sz+1); if(!buf){fclose(f);return NULL;}
    if (sz>0 && fread(buf,1,(size_t)sz,f)!=(size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f); buf[sz]=0; *len_out=(size_t)sz; return buf;
}
static int census_compare(const char *census_path, const sc3_gguf_t *g, char *err, size_t errcap) {
    size_t len=0; char *text=read_whole_file(census_path,&len); (void)len;
    if (!text) { snprintf(err,errcap,"census_unreadable path=%s",census_path); return -1; }
    char **objs=NULL; uint64_t nobj=0;
    if (json_array_objects(text,"tensors",&objs,&nobj)) { snprintf(err,errcap,"census_tensors_array_parse_failed"); free(text); return -1; }
    /* shard-0 fields */
    char **sobjs=NULL; uint64_t ns=0;
    long long shard_align=-1, actual=-1; unsigned long long shard_ds=0, shard_size=0;
    if (json_array_objects(text,"shards",&sobjs,&ns) || ns!=1) {
        snprintf(err,errcap,"census_shards_expected_1 got=%llu",(unsigned long long)ns);
        for(uint64_t i=0;i<nobj;i++)free(objs[i]);
        free(objs);
        for(uint64_t i=0;i<ns;i++)free(sobjs[i]);
        free(sobjs); free(text); return -1;
    }
    json_get_ll(sobjs[0],"alignment",&shard_align);
    json_get_ll(sobjs[0],"actual_tensors",&actual);
    json_get_ull(sobjs[0],"data_start",&shard_ds);
    json_get_ull(sobjs[0],"size",&shard_size);
    for(uint64_t i=0;i<ns;i++)free(sobjs[i]);
    free(sobjs);
    if ((uint64_t)shard_align!=g->alignment || shard_ds!=g->data_start || shard_size!=g->file_size || (uint64_t)actual!=g->n_tensors) {
        snprintf(err,errcap,"census_shard_mismatch alignment=%lld data_start=%llu size=%llu actual=%lld",
                 shard_align,shard_ds,shard_size,actual);
        for(uint64_t i=0;i<nobj;i++)free(objs[i]);
        free(objs); free(text); return -1;
    }
    if (nobj!=g->n_tensors) {
        snprintf(err,errcap,"census_count_mismatch census=%llu parser=%llu",(unsigned long long)nobj,(unsigned long long)g->n_tensors);
        for(uint64_t i=0;i<nobj;i++)free(objs[i]);
        free(objs); free(text); return -1;
    }
    census_rec_t *recs=calloc(nobj,sizeof *recs);
    if(!recs){snprintf(err,errcap,"census_alloc_failed");for(uint64_t i=0;i<nobj;i++)free(objs[i]);free(objs);free(text);return -1;}
    for(uint64_t i=0;i<nobj;i++) {
        census_rec_t *rc=&recs[i];
        const char *badfield=NULL;
        if (json_get_str(objs[i],"name",rc->name,sizeof rc->name)) badfield="name";
        else if (json_get_str(objs[i],"type",rc->type,sizeof rc->type)) badfield="type";
        else if (json_get_ll(objs[i],"type_id",&rc->type_id)) badfield="type_id";
        else if (json_get_ll(objs[i],"shard",&rc->shard)) badfield="shard";
        else if (json_get_ll(objs[i],"idx",&rc->idx)) badfield="idx";
        else if (json_get_ull(objs[i],"nbytes",&rc->nbytes)) badfield="nbytes";
        else if (json_get_ull(objs[i],"file_offset",&rc->file_offset)) badfield="file_offset";
        else if (json_get_dims(objs[i],rc->dims,&rc->ndims)) badfield="dims";
        if (badfield) {
            snprintf(err,errcap,"census_record_parse_failed idx=%llu field=%s",(unsigned long long)i,badfield);
            for(uint64_t j=0;j<nobj;j++)free(objs[j]);
            free(objs); free(recs); free(text); return -1;
        }
    }
    for(uint64_t i=0;i<nobj;i++)free(objs[i]);
    free(objs); free(text);
    for(uint64_t i=0;i<g->n_tensors;i++) {
        const sc3_tensor_t *t=&g->tensors[i];
        const census_rec_t *rc=NULL;
        for(uint64_t j=0;j<nobj;j++) if(strcmp(recs[j].name,t->name)==0){rc=&recs[j];break;}
        if (!rc) { snprintf(err,errcap,"census_missing_tensor tensor=%s",t->name); free(recs); return -1; }
        const char *tname=sc2_loader_type_name(t->type_id);
        int dims_ok = ((uint32_t)rc->ndims==t->ndims);
        if (dims_ok) for(uint32_t d=0;d<t->ndims;d++) if(rc->dims[d]!=t->dims[d]) dims_ok=0;
        if (rc->type_id!=(long long)t->type_id || strcmp(rc->type,tname)!=0 || !dims_ok ||
            rc->nbytes!=t->nbytes || rc->file_offset!=t->file_offset || rc->shard!=0) {
            snprintf(err,errcap,"census_mismatch tensor=%s parser_type=%s/%u parser_nbytes=%llu parser_file_offset=%llu census_type=%s/%lld census_nbytes=%llu census_file_offset=%llu",
                     t->name,tname,t->type_id,(unsigned long long)t->nbytes,(unsigned long long)t->file_offset,
                     rc->type,rc->type_id,rc->nbytes,rc->file_offset);
            free(recs); return -1;
        }
    }
    free(recs);
    return 0;
}

/* ---------- pinned identity ---------- */
static int pinned_identity(const sc3_gguf_t *g, char *err, size_t errcap) {
    uint64_t n_f32=0,n_q40=0,n_q41=0,n_q6k=0,total_native=0,per_layer[28]={0};
    int has_token=0, has_output_norm=0, has_output_weight=0;
    int q41_names_ok=1;
    for(uint64_t i=0;i<g->n_tensors;i++) {
        const sc3_tensor_t *t=&g->tensors[i]; total_native+=t->nbytes;
        switch(t->type_id){case 0:n_f32++;break;case 2:n_q40++;break;case 3:n_q41++;break;case 14:n_q6k++;break;
          default:snprintf(err,errcap,"pinned_unexpected_type tensor=%s type_id=%u",t->name,t->type_id);return -1;}
        if (strcmp(t->name,"token_embd.weight")==0){has_token=1; if(t->type_id!=14||t->ndims!=2||t->dims[0]!=2048||t->dims[1]!=151936){snprintf(err,errcap,"pinned_token_embd_shape tensor=%s",t->name);return -1;}}
        if (strcmp(t->name,"output_norm.weight")==0) has_output_norm=1;
        if (strcmp(t->name,"output.weight")==0) has_output_weight=1;
        if (t->type_id==3) {
            if (!(strcmp(t->name,"blk.0.ffn_down.weight")==0||strcmp(t->name,"blk.1.ffn_down.weight")==0||strcmp(t->name,"blk.2.ffn_down.weight")==0)) q41_names_ok=0;
            if (t->ndims!=2||t->dims[0]!=6144||t->dims[1]!=2048){snprintf(err,errcap,"pinned_q41_shape tensor=%s",t->name);return -1;}
        }
        if (t->type_id==0) {
            if (t->ndims!=2) { /* fallthrough to checks below */ }
            if (t->ndims!=1 || !(t->dims[0]==2048||t->dims[0]==128)) {snprintf(err,errcap,"pinned_f32_not_1d_norm tensor=%s ndims=%u",t->name,t->ndims);return -1;}
        }
        if (t->layer>=0 && t->layer<28) per_layer[t->layer]++;
    }
    if (g->n_tensors!=SC3_EXPECTED_TENSORS||n_q40!=193||n_q41!=3||n_q6k!=1||n_f32!=113||
        !has_token||!has_output_norm||has_output_weight||!q41_names_ok||total_native!=SC3_EXPECTED_NATIVE_BYTES) {
        snprintf(err,errcap,"pinned_counts tensors=%llu Q4_0=%llu Q4_1=%llu Q6_K=%llu F32=%llu token=%d output_norm=%d output_weight=%d q41_names_ok=%d native=%llu",
                 (unsigned long long)g->n_tensors,(unsigned long long)n_q40,(unsigned long long)n_q41,(unsigned long long)n_q6k,(unsigned long long)n_f32,
                 has_token,has_output_norm,has_output_weight,q41_names_ok,(unsigned long long)total_native);
        return -1;
    }
    for(int L=0;L<28;L++) if(per_layer[L]!=11){snprintf(err,errcap,"pinned_layer_count layer=%d count=%llu expected=11",L,(unsigned long long)per_layer[L]);return -1;}
    if (g->file_size!=SC3_EXPECTED_GGUF_SIZE||g->alignment!=32||g->data_start!=5952064ull) {
        snprintf(err,errcap,"pinned_header file_size=%llu alignment=%llu data_start=%llu",(unsigned long long)g->file_size,(unsigned long long)g->alignment,(unsigned long long)g->data_start);
        return -1;
    }
    return 0;
}
static const char *role_flags(const sc3_tensor_t *t) {
    if (strcmp(t->name,"token_embd.weight")==0) return "LM_HEAD_GEMV_670,EMBED_GATHER_ALIAS";
    if (t->type_id==0) {
        if (strstr(t->name,".attn_q_norm.")) return "RAW_1D,ATTN_Q_NORM";
        if (strstr(t->name,".attn_k_norm.")) return "RAW_1D,ATTN_K_NORM";
        if (strstr(t->name,".attn_norm.")) return "RAW_1D,ATTN_NORM";
        if (strstr(t->name,".ffn_norm.")) return "RAW_1D,FFN_NORM";
        if (strcmp(t->name,"output_norm.weight")==0) return "RAW_1D,OUT_NORM";
        return "RAW_1D,NORM";
    }
    return "GEMV";
}
static int order_cmp(const void *a, const void *b) {
    const sc3_tensor_t *ta=*(sc3_tensor_t * const *)a, *tb=*(sc3_tensor_t * const *)b;
    if (ta->layer!=tb->layer) return ta->layer<tb->layer?-1:1;
    if (ta->idx!=tb->idx) return ta->idx<tb->idx?-1:1;
    return 0;
}

int main(int argc, char **argv) {
    const char *gguf_path=NULL,*census_path=NULL,*out_dir=NULL,*expected_sha=NULL;
    long q41_mode=731;
    for(int i=1;i<argc;i++){
        if(!strcmp(argv[i],"--gguf")&&i+1<argc) gguf_path=argv[++i];
        else if(!strcmp(argv[i],"--census-json")&&i+1<argc) census_path=argv[++i];
        else if(!strcmp(argv[i],"--out-dir")&&i+1<argc) out_dir=argv[++i];
        else if(!strcmp(argv[i],"--expected-sha256")&&i+1<argc) expected_sha=argv[++i];
        else if(!strcmp(argv[i],"--q41-mode")&&i+1<argc) q41_mode=strtol(argv[++i],NULL,10);
        else if(!strcmp(argv[i],"--tb-for-mode")&&i+1<argc){
            uint32_t tb=0; uint32_t m=(uint32_t)strtoul(argv[++i],NULL,10);
            if(sc3_tb_for_mode(m,&tb)){fprintf(stderr,"SC3_PACK_FAIL unknown_mode_sizing mode=%u\n",m);return 4;}
            printf("SC3_TB mode=%u tb=%u\n",m,tb); return 0;
        } else if(!strcmp(argv[i],"--selftest-sizing")){
            uint64_t b=0,nt=0,rp=0; int bad=0;
            if(sc3_blob_bytes_checked(151936,2048,670,8,&b,&nt,&rp)||b!=272498688ull||nt!=594||rp!=18992){printf("SELFTEST_SIZING_FAIL 670 bytes=%llu ntiles=%llu\n",(unsigned long long)b,(unsigned long long)nt);bad=1;}
            if(sc3_blob_bytes_checked(2048,6144,731,8,&b,&nt,&rp)||b!=9437184ull){printf("SELFTEST_SIZING_FAIL 731 bytes=%llu\n",(unsigned long long)b);bad=1;}
            if(sc3_blob_bytes_checked(6144,2048,628,8,&b,&nt,&rp)||b!=7077888ull){printf("SELFTEST_SIZING_FAIL 628 bytes=%llu\n",(unsigned long long)b);bad=1;}
            uint32_t tb=0;
            if(sc3_tb_for_mode(682,&tb)==0){printf("SELFTEST_SIZING_FAIL mode682_must_refuse\n");bad=1;}
            if(sc3_tb_for_mode(999,&tb)==0){printf("SELFTEST_SIZING_FAIL mode999_must_refuse\n");bad=1;}
            printf("SELFTEST_SIZING %s 670=272498688 731_down=9437184 628_6144x2048=7077888 refuse_682=1 refuse_999=1\n",bad?"FAIL":"PASS");
            return bad?4:0;
        } else if(!strcmp(argv[i],"--selftest-shape")){
            int bk=sc2_loader_shape_gate(512,100,8,"badK")==-1;
            int br=sc2_loader_shape_gate(511,512,8,"badR")==-1;
            int gd=sc2_loader_shape_gate(512,512,8,"good")==0;
            printf("SELFTEST_SHAPE badK100_refused=%d badR511_refused=%d good_accepted=%d\n",bk,br,gd);
            return (bk&&br&&gd)?0:4;
        } else { fprintf(stderr,"SC3_PACK_FAIL unknown_or_missing_arg %s\n",argv[i]); return 2; }
    }
    if(!gguf_path||!census_path||!out_dir||!expected_sha){fprintf(stderr,"SC3_PACK_FAIL usage_missing_required --gguf --census-json --out-dir --expected-sha256\n");return 2;}
    if(q41_mode!=731){fprintf(stderr,"SC3_PACK_FAIL q41_mode_refusal requested=%ld pack_requires=731 never_folded\n",q41_mode);return 4;}
    if(strlen(expected_sha)!=64){fprintf(stderr,"SC3_PACK_FAIL expected_sha256_length len=%zu\n",strlen(expected_sha));return 2;}
    char exp_lc[65]; for(int i=0;i<64;i++){char c=expected_sha[i]; if(!isxdigit((unsigned char)c)){fprintf(stderr,"SC3_PACK_FAIL expected_sha256_not_hex\n");return 2;} exp_lc[i]=(char)tolower((unsigned char)c);} exp_lc[64]=0;
    if(path_exists(out_dir)){fprintf(stderr,"SC3_PACK_FAIL out_dir_exists path=%s\n",out_dir);return 4;}

    sc3_gguf_t g; char err[1024];
    if(sc3_parse_gguf(gguf_path,&g,err,sizeof err)){fprintf(stderr,"SC3_PACK_FAIL %s\n",err);sc3_free_gguf(&g);return 4;}
    /* SHA gate after the checked structural parse, before any packing:
     * structural refusals name their tensor/check; a sha mismatch on a
     * structurally valid file still refuses before output. */
    char gguf_sha[65];
    if(sc3_sha256_file(gguf_path,gguf_sha)||strcmp(gguf_sha,exp_lc)!=0){
        fprintf(stderr,"SC3_PACK_FAIL sha256_mismatch gguf=%s%cactual=%s expected=%s\n",gguf_path, gguf_sha[0]?' ':' ', gguf_sha[0]?gguf_sha:"unreadable", exp_lc);
        sc3_free_gguf(&g); return 4;
    }
    if(census_compare(census_path,&g,err,sizeof err)){fprintf(stderr,"SC3_PACK_FAIL %s\n",err);sc3_free_gguf(&g);return 4;}
    if(pinned_identity(&g,err,sizeof err)){fprintf(stderr,"SC3_PACK_FAIL %s\n",err);sc3_free_gguf(&g);return 4;}
    char census_sha[65]; if(sc3_sha256_file(census_path,census_sha)){fprintf(stderr,"SC3_PACK_FAIL census_sha_failed\n");sc3_free_gguf(&g);return 4;}
    /* MemAvailable gate: largest tensor + 2 GiB reserve */
    uint64_t largest=0; for(uint64_t i=0;i<g.n_tensors;i++) if(g.tensors[i].nbytes>largest) largest=g.tensors[i].nbytes;
    uint64_t memav=sc3_mem_available_bytes();
    if(memav==(uint64_t)-1 || memav < largest + (2ull<<30)){
        fprintf(stderr,"SC3_PACK_FAIL mem_gate mem_available=%llu need_at_least=%llu (largest_tensor+2GiB)\n",(unsigned long long)memav,(unsigned long long)(largest+(2ull<<30)));
        sc3_free_gguf(&g); return 4;
    }
    /* ordered copy (strict layer order, stable by directory idx) */
    uint64_t n=g.n_tensors;
    sc3_tensor_t *ord=malloc(n*sizeof *ord); sc3_tensor_t **optrs=malloc(n*sizeof *optrs);
    if(!ord||!optrs){fprintf(stderr,"SC3_PACK_FAIL alloc_ordered\n");free(ord);free(optrs);sc3_free_gguf(&g);return 4;}
    for(uint64_t i=0;i<n;i++){ord[i]=g.tensors[i]; optrs[i]=&ord[i];}
    /* sort pointers by (layer, idx), then rewrite ord in that order */
    qsort(optrs,n,sizeof *optrs,order_cmp);
    { sc3_tensor_t *tmp=malloc(n*sizeof *tmp); if(!tmp){fprintf(stderr,"SC3_PACK_FAIL alloc_tmp\n");free(ord);free(optrs);sc3_free_gguf(&g);return 4;}
      for(uint64_t i=0;i<n;i++) tmp[i]=*optrs[i];
      memcpy(ord,tmp,n*sizeof *ord); free(tmp); }
    free(optrs);
    /* mode assignment + sizing + offsets */
    uint64_t cursor=0,total_pad=0; uint64_t cnt628=0,cnt731=0,cnt670=0,cntraw=0;
    uint64_t sum628=0,sum731=0,sum670=0,sumraw=0;
    for(uint64_t i=0;i<n;i++){
        sc3_tensor_t *t=&ord[i];
        if(sc3_pack_mode_for_type(t->type_id,t->ndims,&t->mode_pack)){
            fprintf(stderr,"SC3_PACK_FAIL pack_mode_unmapped tensor=%s type_id=%u ndims=%u\n",t->name,t->type_id,t->ndims);
            free(ord);sc3_free_gguf(&g);return 4;
        }
        if(t->type_id==3 && t->mode_pack!=731){fprintf(stderr,"SC3_PACK_FAIL q41_not_731 tensor=%s mode=%u\n",t->name,t->mode_pack);free(ord);sc3_free_gguf(&g);return 4;}
        uint64_t aligned=(cursor+SC3_ALIGN_PACK-1)/SC3_ALIGN_PACK*SC3_ALIGN_PACK;
        total_pad+=aligned-cursor; cursor=aligned;
        t->pack_offset=cursor;
        if(t->mode_pack==SC3_MODE_RAW_1D){
            t->tb=0; t->ntiles_per_seg=0; t->pad_rows_total=0; t->pack_nbytes=t->nbytes; cntraw++; sumraw+=t->pack_nbytes;
        } else {
            uint64_t R=t->dims[1], K=t->dims[0];
            if(sc3_blob_bytes_checked(R,K,t->mode_pack,SC3_NTH,&t->pack_nbytes,&t->ntiles_per_seg,NULL)){
                fprintf(stderr,"SC3_PACK_FAIL blob_sizing tensor=%s mode=%u R=%llu K=%llu\n",t->name,t->mode_pack,(unsigned long long)R,(unsigned long long)K);
                free(ord);sc3_free_gguf(&g);return 4;
            }
            sc3_tb_for_mode(t->mode_pack,&t->tb);
            uint64_t rows_per=R/SC3_NTH;
            if(t->mode_pack==628 && (rows_per%32)!=0){
                /* reused 628 writer zero-fills only global-r>=R pad; the
                 * pinned file has rows_per%32==0 for all 193 (asserted
                 * here) so segment-local pad lanes do not arise. */
                fprintf(stderr,"SC3_PACK_FAIL shape_628_segment_pad tensor=%s R=%llu rows_per=%llu\n",t->name,(unsigned long long)R,(unsigned long long)rows_per);
                free(ord);sc3_free_gguf(&g);return 4;
            }
            t->pad_rows_total=SC3_NTH*t->ntiles_per_seg*32 - R; (void)rows_per;
            if(t->mode_pack==628){cnt628++;sum628+=t->pack_nbytes;}
            else if(t->mode_pack==731){cnt731++;sum731+=t->pack_nbytes;}
            else if(t->mode_pack==670){cnt670++;sum670+=t->pack_nbytes;}
        }
        cursor+=t->pack_nbytes;
    }
    if(total_pad!=0){fprintf(stderr,"SC3_PACK_FAIL align128_pad_nonzero total_pad=%llu pinned_file_expect=0\n",(unsigned long long)total_pad);free(ord);sc3_free_gguf(&g);return 4;}
    if(cursor!=SC3_EXPECTED_PACK_BYTES||cnt628!=193||cnt731!=3||cnt670!=1||cntraw!=113||
       sum628!=771489792ull||sum731!=28311552ull||sum670!=272498688ull||sumraw!=495616ull){
        fprintf(stderr,"SC3_PACK_FAIL pinned_totals pack=%llu 628:%llu/%llu 731:%llu/%llu 670:%llu/%llu RAW:%llu/%llu\n",
            (unsigned long long)cursor,(unsigned long long)cnt628,(unsigned long long)sum628,(unsigned long long)cnt731,(unsigned long long)sum731,
            (unsigned long long)cnt670,(unsigned long long)sum670,(unsigned long long)cntraw,(unsigned long long)sumraw);
        free(ord);sc3_free_gguf(&g);return 4;
    }
    if(sc3_assign_arena_plans(ord,n,SC3_HEADER_RESERVE_BYTES)){fprintf(stderr,"SC3_PACK_FAIL arena_plan_overflow\n");free(ord);sc3_free_gguf(&g);return 4;}
    /* arena totals + strict-2 scan + proof numbers */
    uint64_t a3sum[3]={0,0,0}, r2sum[2]={0,0}; uint64_t cum_blk8=0;
    for(uint64_t i=0;i<n;i++){a3sum[ord[i].arena_512x3_id]+=ord[i].pack_nbytes; r2sum[ord[i].arena_2x512_reloc_id]+=ord[i].pack_nbytes;
        if(ord[i].layer<=8) cum_blk8+=ord[i].pack_nbytes;}
    uint64_t feasible_h[4];
    uint64_t hs[4]={0,4096,65536,131072};
    for(int k=0;k<4;k++) feasible_h[k]=sc3_strict2_feasible_count(ord,n,hs[k],0);
    uint64_t feasible_both_h131072=sc3_strict2_feasible_count(ord,n,131072,1);
    uint64_t after_attn_norm=0, after_attn_output=0;
    { uint64_t run=0; int seen_norm=0,seen_out=0;
      for(uint64_t i=0;i<n;i++){ run+=ord[i].pack_nbytes;
        if(!seen_norm && strcmp(ord[i].name,"blk.9.attn_norm.weight")==0){after_attn_norm=run;seen_norm=1;}
        if(!seen_out && strcmp(ord[i].name,"blk.9.attn_output.weight")==0){after_attn_output=run;seen_out=1;} } }
    uint64_t remainder=cursor-cum_blk8;
    int64_t window_low=(int64_t)remainder-(int64_t)SC3_512_MIB; /* P >= remainder-C */
    if(window_low<0) window_low=0;
    int64_t window_high=(int64_t)SC3_512_MIB-(int64_t)SC3_HEADER_RESERVE_BYTES-(int64_t)cum_blk8;
    if(a3sum[0]!=534537216ull||a3sum[1]!=509921280ull||a3sum[2]!=28337152ull||
       r2sum[0]!=536739840ull||r2sum[1]!=536055808ull||
       feasible_h[0]||feasible_h[1]||feasible_h[2]||feasible_h[3]||feasible_both_h131072||
       after_attn_norm-cum_blk8!=1188352ull||after_attn_output-cum_blk8!=3547648ull){
        fprintf(stderr,"SC3_PACK_FAIL arena_plan_pinned_mismatch a3=%llu,%llu,%llu reloc=%llu,%llu feas=%llu,%llu,%llu,%llu/%llu blk9pref_norm=%lld blk9pref_out=%lld\n",
          (unsigned long long)a3sum[0],(unsigned long long)a3sum[1],(unsigned long long)a3sum[2],
          (unsigned long long)r2sum[0],(unsigned long long)r2sum[1],
          (unsigned long long)feasible_h[0],(unsigned long long)feasible_h[1],(unsigned long long)feasible_h[2],(unsigned long long)feasible_h[3],(unsigned long long)feasible_both_h131072,
          (long long)(after_attn_norm-cum_blk8),(long long)(after_attn_output-cum_blk8));
        free(ord);sc3_free_gguf(&g);return 4;
    }
    /* create out dir + temp blobs */
    if(mkdir(out_dir,0755)!=0){fprintf(stderr,"SC3_PACK_FAIL mkdir_out_dir path=%s errno=%s\n",out_dir,strerror(errno));free(ord);sc3_free_gguf(&g);return 4;}
    char tmp_path[4096],fin_path[4096],mtmp_path[4096],mfin_path[4096];
    snprintf(tmp_path,sizeof tmp_path,"%s/blobs.bin.tmp",out_dir);
    snprintf(fin_path,sizeof fin_path,"%s/blobs.bin",out_dir);
    snprintf(mtmp_path,sizeof mtmp_path,"%s/manifest.json.tmp",out_dir);
    snprintf(mfin_path,sizeof mfin_path,"%s/manifest.json",out_dir);
    int infd=open(gguf_path,O_RDONLY);
    int outfd=open(tmp_path,O_CREAT|O_EXCL|O_WRONLY,0644);
    if(infd<0||outfd<0){fprintf(stderr,"SC3_PACK_FAIL open_tmp errno=%s\n",strerror(errno));if(infd>=0)close(infd);if(outfd>=0)close(outfd);free(ord);sc3_free_gguf(&g);return 4;}
    int rc=4;
    for(uint64_t i=0;i<n;i++){
        sc3_tensor_t *t=&ord[i];
        uint8_t *native=malloc(t->nbytes?t->nbytes:1);
        uint8_t *pack=calloc(1,t->pack_nbytes?t->pack_nbytes:1);
        if(!native||!pack){fprintf(stderr,"SC3_PACK_FAIL alloc_tensor tensor=%s\n",t->name);free(native);free(pack);goto done;}
        if(read_full_at(infd,native,t->nbytes,t->file_offset)){fprintf(stderr,"SC3_PACK_FAIL short_read tensor=%s\n",t->name);free(native);free(pack);goto done;}
        if(t->mode_pack==628) sc2_write_blob_628(pack,native,(int)t->dims[1],(int)t->dims[0],(int)SC3_NTH);
        else if(t->mode_pack==731) sc3_write_blob_731(pack,native,t->dims[1],t->dims[0],SC3_NTH);
        else if(t->mode_pack==670) sc3_write_blob_670(pack,native,t->dims[1],t->dims[0],SC3_NTH);
        else memcpy(pack,native,t->nbytes);
        free(native);
        if(write_all_at(outfd,pack,t->pack_nbytes,t->pack_offset)){fprintf(stderr,"SC3_PACK_FAIL write_tensor tensor=%s\n",t->name);free(pack);goto done;}
        free(pack);
    }
    if(ftruncate(outfd,(off_t)cursor)!=0||fsync(outfd)!=0){fprintf(stderr,"SC3_PACK_FAIL fsync_blobs\n");goto done;}
    close(outfd); outfd=-1;
    if(rename(tmp_path,fin_path)!=0){fprintf(stderr,"SC3_PACK_FAIL rename_blobs errno=%s\n",strerror(errno));goto done;}
    /* manifest */
    {
        FILE *mf=fopen(mtmp_path,"wx"); if(!mf){fprintf(stderr,"SC3_PACK_FAIL open_manifest_tmp\n");goto done;}
        fprintf(mf,"{\n");
        fprintf(mf,"  \"format\": \"sc3-repack-phase1/v1\",\n");
        fprintf(mf,"  \"claim_boundary\": \""); json_escape(mf,CLAIM_BOUNDARY); fprintf(mf,"\",\n");
        fprintf(mf,"  \"gguf\": {\"path\": \""); json_escape(mf,gguf_path); fprintf(mf,"\", \"sha256\": \"%s\", \"size\": %llu, \"alignment\": %llu, \"data_start\": %llu, \"header_end\": %llu, \"tensor_count\": %llu, \"metadata_kv_count\": %llu},\n",
            gguf_sha,(unsigned long long)g.file_size,(unsigned long long)g.alignment,(unsigned long long)g.data_start,(unsigned long long)g.header_end,(unsigned long long)g.n_tensors,(unsigned long long)g.n_kv);
        fprintf(mf,"  \"census\": {\"path\": \""); json_escape(mf,census_path); fprintf(mf,"\", \"sha256\": \"%s\", \"tensor_count\": %llu, \"shards\": 1},\n",
            census_sha,(unsigned long long)g.n_tensors);
        /* mem_available is recorded on stdout/proof logs, not here: the
         * manifest must be byte-identical across determinism runs. */
        fprintf(mf,"  \"pinned\": {\"tensor_count\": 310, \"native_bytes\": %llu, \"pack_bytes\": %llu, \"type_counts\": {\"F32\": 113, \"Q4_0\": 193, \"Q4_1\": 3, \"Q6_K\": 1}, \"mode_counts\": {\"628\": 193, \"731\": 3, \"670\": 1, \"RAW_1D\": 113}, \"mode_bytes\": {\"628\": %llu, \"731\": %llu, \"670\": %llu, \"RAW_1D\": %llu}, \"q41_names\": [\"blk.0.ffn_down.weight\", \"blk.1.ffn_down.weight\", \"blk.2.ffn_down.weight\"], \"tied_count\": 1},\n",
            (unsigned long long)SC3_EXPECTED_NATIVE_BYTES,(unsigned long long)cursor,
            (unsigned long long)sum628,(unsigned long long)sum731,(unsigned long long)sum670,(unsigned long long)sumraw);
        fprintf(mf,"  \"rounding_contract\": {\"fp16_to_fp32\": \"exact widening of fp16-origin values\", \"fp32_to_fp16_670_dv\": \"round-to-nearest-even of float(fp16(d)) * float(scale_int8) computed as a float multiply\", \"mode731_coef\": \"static fp32(m) at tile+640, never folded with asum; asum32 rides act vec8 (1152 B/kt) in later phases\", \"mode628_scales\": \"raw fp16 d bits, pair-interleaved h=2j+(kt&1)\"},\n");
        fprintf(mf,"  \"header_reserve_bytes\": %llu,\n",(unsigned long long)SC3_HEADER_RESERVE_BYTES);
        fprintf(mf,"  \"pack\": {\"total_bytes\": %llu, \"align\": %llu, \"align_pad_bytes\": 0, \"order\": \"strict layer order (token_embd -2, blk.0..27 ascending stable, output_norm 9999 last)\"},\n",
            (unsigned long long)cursor,(unsigned long long)SC3_ALIGN_PACK);
        fprintf(mf,"  \"arena_plans\": {\n");
        fprintf(mf,"    \"plan_1gib_1arena\": {\"status\": \"PRIMARY\", \"arenas\": 1, \"cap_bytes\": %llu, \"header_reserve_bytes\": %llu, \"blobs_bytes\": %llu, \"total_bytes\": %llu, \"margin_bytes\": %llu},\n",
            (unsigned long long)SC3_ONE_GIB,(unsigned long long)SC3_HEADER_RESERVE_BYTES,(unsigned long long)cursor,
            (unsigned long long)(cursor+SC3_HEADER_RESERVE_BYTES),(unsigned long long)(SC3_ONE_GIB-cursor-SC3_HEADER_RESERVE_BYTES));
        fprintf(mf,"    \"plan_512mib_3arena\": {\"status\": \"SAFE_ALTERNATE\", \"arenas\": 3, \"cap_bytes_each\": %llu, \"header_reserve_bytes_each\": %llu, \"splits\": \"after blk.8 and after blk.26 (layer-complete)\", \"arena_blobs_bytes\": [%llu, %llu, %llu], \"arena_total_bytes\": [%llu, %llu, %llu], \"arena_margin_bytes\": [%llu, %llu, %llu]},\n",
            (unsigned long long)SC3_512_MIB,(unsigned long long)SC3_HEADER_RESERVE_BYTES,
            (unsigned long long)a3sum[0],(unsigned long long)a3sum[1],(unsigned long long)a3sum[2],
            (unsigned long long)(a3sum[0]+SC3_HEADER_RESERVE_BYTES),(unsigned long long)(a3sum[1]+SC3_HEADER_RESERVE_BYTES),(unsigned long long)(a3sum[2]+SC3_HEADER_RESERVE_BYTES),
            (unsigned long long)(SC3_512_MIB-a3sum[0]-SC3_HEADER_RESERVE_BYTES),(unsigned long long)(SC3_512_MIB-a3sum[1]-SC3_HEADER_RESERVE_BYTES),(unsigned long long)(SC3_512_MIB-a3sum[2]-SC3_HEADER_RESERVE_BYTES));
        fprintf(mf,"    \"plan_2x512mib_strict\": {\"status\": \"INFEASIBLE\", \"cap_bytes_each\": %llu, \"feasible_count_h0\": %llu, \"feasible_count_h4096\": %llu, \"feasible_count_h65536\": %llu, \"feasible_count_h131072\": %llu, \"feasible_count_h131072_both_arenas\": %llu, \"cum_after_blk8_bytes\": %llu, \"remainder_after_blk8_bytes\": %llu, \"remainder_over_cap_bytes\": %lld, \"required_prefix_window_h131072\": [%lld, %lld], \"attainable_prefix_after_blk9_attn_norm_bytes\": %lld, \"attainable_after_blk9_attn_output_bytes\": %lld},\n",
            (unsigned long long)SC3_512_MIB,
            (unsigned long long)feasible_h[0],(unsigned long long)feasible_h[1],(unsigned long long)feasible_h[2],(unsigned long long)feasible_h[3],(unsigned long long)feasible_both_h131072,
            (unsigned long long)cum_blk8,(unsigned long long)remainder,(long long)((int64_t)remainder-(int64_t)SC3_512_MIB),
            (long long)window_low,(long long)window_high,
            (long long)(after_attn_norm-cum_blk8),(long long)(after_attn_output-cum_blk8));
        fprintf(mf,"    \"plan_2x512mib_relocated\": {\"status\": \"FEASIBLE_NONSTRICT\", \"requires\": \"explicit strict-order waiver\", \"cap_bytes_each\": %llu, \"header_reserve_bytes_each\": %llu, \"arena_blobs_bytes\": [%llu, %llu], \"arena_total_bytes\": [%llu, %llu], \"arena_margin_bytes\": [%llu, %llu], \"rule\": \"arena0 = token_embd + blk.0-8 GEMV tensors + blk.9 attn_k/attn_v (blk.0-8 norms relocated to arena1); metadata only, pack order unchanged\"}\n",
            (unsigned long long)SC3_512_MIB,(unsigned long long)SC3_HEADER_RESERVE_BYTES,
            (unsigned long long)r2sum[0],(unsigned long long)r2sum[1],
            (unsigned long long)(r2sum[0]+SC3_HEADER_RESERVE_BYTES),(unsigned long long)(r2sum[1]+SC3_HEADER_RESERVE_BYTES),
            (unsigned long long)(SC3_512_MIB-r2sum[0]-SC3_HEADER_RESERVE_BYTES),(unsigned long long)(SC3_512_MIB-r2sum[1]-SC3_HEADER_RESERVE_BYTES));
        fprintf(mf,"  },\n");
        fprintf(mf,"  \"tensors\": [\n");
        for(uint64_t i=0;i<n;i++){
            sc3_tensor_t *t=&ord[i];
            uint64_t R = (t->ndims==2)?t->dims[1]:0;
            uint64_t K = t->dims[0];
            fprintf(mf,"    {\"idx\": %u, \"name\": \"",t->idx); json_escape(mf,t->name);
            fprintf(mf,"\", \"type_id\": %u, \"type\": \"%s\", \"mode_pack\": \"%s\", \"R\": %llu, \"K\": %llu, \"ndims\": %u, \"native_file_offset\": %llu, \"native_nbytes\": %llu, \"pack_offset\": %llu, \"pack_nbytes\": %llu, \"tb\": %u, \"ntiles_per_seg\": %llu, \"pad_rows\": %llu, \"layer\": %lld, \"role_flags\": \"%s\", \"arena_id_1gib\": %u, \"off_in_arena_1gib\": %llu, \"arena_id_512mib\": %u, \"off_in_arena_512mib\": %llu, \"arena_id_2x512_relocated\": %u, \"off_in_arena_2x512_relocated\": %llu}%s\n",
                t->type_id, sc2_loader_type_name(t->type_id), sc3_mode_name(t->mode_pack),
                (unsigned long long)R,(unsigned long long)K,t->ndims,
                (unsigned long long)t->file_offset,(unsigned long long)t->nbytes,
                (unsigned long long)t->pack_offset,(unsigned long long)t->pack_nbytes,
                t->tb,(unsigned long long)t->ntiles_per_seg,(unsigned long long)t->pad_rows_total,
                (long long)t->layer, role_flags(t),
                t->arena_1gib_id,(unsigned long long)t->arena_1gib_off,
                t->arena_512x3_id,(unsigned long long)t->arena_512x3_off,
                t->arena_2x512_reloc_id,(unsigned long long)t->arena_2x512_reloc_off,
                (i+1<n)?",":"");
        }
        fprintf(mf,"  ]\n}\n");
        if(fflush(mf)!=0||fsync(fileno(mf))!=0){fprintf(stderr,"SC3_PACK_FAIL fsync_manifest\n");fclose(mf);goto done;}
        fclose(mf);
        if(rename(mtmp_path,mfin_path)!=0){fprintf(stderr,"SC3_PACK_FAIL rename_manifest errno=%s\n",strerror(errno));goto done;}
    }
    rc=0;
done:
    if(outfd>=0) close(outfd);
    if(infd>=0) close(infd);
    if(rc==0){
        printf("SC3_PACK_OK tensors=%llu pack_bytes=%llu gguf_sha256=%s census_sha256=%s mem_available=%llu\n",
            (unsigned long long)n,(unsigned long long)cursor,gguf_sha,census_sha,(unsigned long long)memav);
        printf("SC3_PACK_MODES 628=%llu/%llu 731=%llu/%llu 670=%llu/%llu RAW_1D=%llu/%llu\n",
            (unsigned long long)cnt628,(unsigned long long)sum628,(unsigned long long)cnt731,(unsigned long long)sum731,
            (unsigned long long)cnt670,(unsigned long long)sum670,(unsigned long long)cntraw,(unsigned long long)sumraw);
        printf("SC3_PACK_ARENAS 1gib_total=%llu 512x3_blobs=%llu,%llu,%llu reloc_blobs=%llu,%llu strict2_feasible_h131072=%llu\n",
            (unsigned long long)(cursor+SC3_HEADER_RESERVE_BYTES),
            (unsigned long long)a3sum[0],(unsigned long long)a3sum[1],(unsigned long long)a3sum[2],
            (unsigned long long)r2sum[0],(unsigned long long)r2sum[1],(unsigned long long)feasible_h[3]);
    }
    free(ord); sc3_free_gguf(&g);
    return rc;
}
