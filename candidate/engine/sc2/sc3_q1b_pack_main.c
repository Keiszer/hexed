/* Q1-2 sharded repack driver (host-only).
 *
 * Usage:
 *   sc3_q1b_pack --shard-list f0,f1,... --out-dir ABSENT_DIR
 *                [--name-prefix p1,p2,...] [--pack-file NAME]
 *   sc3_q1b_pack --selftest
 *
 * Inputs are an explicit shard list (split.no order) — never --dir,
 * never glob. Writes <out>/<pack-file> (default pack.bin) and
 * <out>/MANIFEST2.json. Disk preflight refuses before creating the
 * output dir when pack_bytes > free-10GiB (field=disk_floor).
 * With --name-prefix, tensors are selected by name prefix and
 * unmapped/unsupported tensors are recorded as excluded (converter
 * fallback class, e.g. K=4 conv1d); without it every tensor must map.
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <errno.h>
#include "sc3_repack.h"
#include "sc2_writers.h" /* sc2_write_blob_628 / _702 (read-only reuse) */

#define DISK_FLOOR_BYTES (10ull << 30)

static int fail2(const char *field, const char *detail) {
    fprintf(stderr, "SC3Q1BPACK_REFUSE field=%s detail=%s\n", field, detail);
    return 2;
}
static int path_exists(const char *p) { struct stat st; return stat(p, &st) == 0; }
static const char *type_name_of(uint32_t tid) {
    switch (tid) {
    case 0: return "F32"; case 1: return "F16"; case 2: return "Q4_0";
    case 3: return "Q4_1"; case 6: return "Q5_0"; case 7: return "Q5_1";
    case 8: return "Q8_0"; case 9: return "Q8_1"; case 12: return "Q4_K";
    case 14: return "Q6_K"; case 20: return "IQ4_NL"; case 30: return "BF16";
    default: return "UNKNOWN";
    }
}
static void json_escape(FILE *f, const char *s) {
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') fprintf(f, "\\%c", c);
        else if (c < 32) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
}

typedef struct {
    int shard;
    sc3_tensor_t *t;
    uint32_t mode;      /* pack mode or SC3_MODE_RAW_1D; 0xFFFFFFFF = excluded */
    uint64_t R, K, slice_R, slice_K, n_slices;
    uint64_t pack_nbytes, pad_rows;
    uint64_t pack_offset;
    char why[64];
} ent_t;

static int mode_usable(uint32_t mode, uint64_t R, uint64_t K, char *why, size_t cap) {
    switch (mode) {
    case SC3_MODE_RAW_1D: return 1;
    case 510:
        if (K % 32) { snprintf(why, cap, "shape_K_not_multiple_32"); return 0; }
        return 1;
    case 702:
        if (K % 32 || R % 8) { snprintf(why, cap, "shape_K32_R8"); return 0; }
        return 1;
    case 647: case 650: case 701: case 628: case 731: case 670:
        if (K % 256 || R % 8) { snprintf(why, cap, "shape_K256_R8"); return 0; }
        return 1;
    default:
        snprintf(why, cap, "unmapped_mode"); return 0;
    }
}

static int selftest(void) {
    uint32_t tb = 0; uint64_t b = 0, nt = 0, rp = 0; int bad = 0;
    struct { uint32_t mode, want; } rows[] = {{647,576},{650,704},{701,2048},{510,1088},{628,576},{731,768},{670,896},{702,4096}};
    for (size_t i = 0; i < sizeof(rows)/sizeof(rows[0]); i++) {
        if (sc3_tb_for_mode(rows[i].mode, &tb) || tb != rows[i].want) bad = 1;
    }
    if (sc3_tb_for_mode(682, &tb) == 0 || sc3_tb_for_mode(999, &tb) == 0) bad = 1;
    if (sc3_blob_bytes_checked(512, 2048, 647, 8, &b, &nt, &rp) || b != 589824ull) bad = 1;
    if (sc3_blob_bytes_checked(2048, 512, 647, 8, &b, &nt, &rp) || b != 589824ull) bad = 1;
    if (sc3_blob_bytes_checked(248320, 2048, 650, 8, &b, &nt, &rp) || b != 349634560ull) bad = 1;
    if (sc3_blob_bytes_checked(2048, 2048, 701, 8, &b, &nt, &rp) || b != 8388608ull) bad = 1;
    /* 510 padded-native sizing: R260 K2048 -> 574464 (fixture pin) */
    {
        uint64_t Rp = ((260ull + 7) / 8) * 8;
        uint64_t pb = Rp * (2048ull + (2048ull / 32) * 2ull);
        if (pb != 574464ull) bad = 1;
    }
    printf("SC3Q1BPACK_SELFTEST_%s tb647=576 tb650=704 tb701=2048 tb510=1088 refuse682=1 refuse999=1\n",
           bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

int main(int argc, char **argv) {
    const char *shard_list = NULL, *out_dir = NULL, *prefixes = NULL;
    const char *pack_file = "pack.bin";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--selftest")) return selftest();
        else if (!strcmp(argv[i], "--shard-list") && i + 1 < argc) shard_list = argv[++i];
        else if (!strcmp(argv[i], "--out-dir") && i + 1 < argc) out_dir = argv[++i];
        else if (!strcmp(argv[i], "--name-prefix") && i + 1 < argc) prefixes = argv[++i];
        else if (!strcmp(argv[i], "--pack-file") && i + 1 < argc) pack_file = argv[++i];
        else { fprintf(stderr, "usage: sc3_q1b_pack --shard-list F,... --out-dir D [--name-prefix P,...] [--pack-file N] | --selftest\n"); return 2; }
    }
    if (!shard_list || !out_dir) { fprintf(stderr, "usage: sc3_q1b_pack --shard-list F,... --out-dir D\n"); return 2; }
    if (path_exists(out_dir)) return fail2("out_dir", "preexisting");

    /* split shard list (copy; caller string untouched) */
    char *list = strdup(shard_list);
    char **paths = NULL; size_t npaths = 0, cappaths = 0;
    char *save = NULL;
    for (char *tok = strtok_r(list, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        if (npaths == cappaths) { cappaths = cappaths ? cappaths * 2 : 8; paths = realloc(paths, cappaths * sizeof *paths); }
        paths[npaths++] = tok;
    }
    if (!npaths) return fail2("shard_list", "empty");
    /* prefixes */
    char *pfx = prefixes ? strdup(prefixes) : NULL;
    char **prefs = NULL; size_t nprefs = 0, cappre = 0;
    if (pfx) {
        char *sv = NULL;
        for (char *tok = strtok_r(pfx, ",", &sv); tok; tok = strtok_r(NULL, ",", &sv)) {
            if (nprefs == cappre) { cappre = cappre ? cappre * 2 : 8; prefs = realloc(prefs, cappre * sizeof *prefs); }
            prefs[nprefs++] = tok;
        }
        if (!nprefs) return fail2("name_prefix", "empty");
    }

    sc3_gguf_t *gs = calloc(npaths, sizeof *gs);
    char err[1024];
    uint64_t total_parsed = 0;
    for (size_t s = 0; s < npaths; s++) {
        if (sc3_parse_gguf_q1b(paths[s], &gs[s], err, sizeof err)) {
            fprintf(stderr, "SC3Q1BPACK_REFUSE field=parse shard=%zu path=%s detail=%s\n", s, paths[s], err);
            return 2;
        }
        total_parsed += gs[s].n_tensors;
    }
    /* duplicate names across shards */
    for (size_t a = 0; a < npaths; a++)
        for (uint64_t i = 0; i < gs[a].n_tensors; i++)
            for (size_t b = a; b < npaths; b++)
                for (uint64_t j = (b == a ? i + 1 : 0); j < gs[b].n_tensors; j++)
                    if (!strcmp(gs[a].tensors[i].name, gs[b].tensors[j].name)) {
                        fprintf(stderr, "SC3Q1BPACK_REFUSE field=duplicate_name tensor=%s shards=%zu,%zu\n",
                                gs[a].tensors[i].name, a, b);
                        return 2;
                    }

    /* set-level split checks (r2 issue 8): if ANY shard bears split
     * metadata, every bearer must declare split_count==npaths and the
     * present split_no values must be in-range and unique (list-order
     * additionally enforced when ALL shards bear metadata). If NO
     * shard bears split metadata the set is accepted with
     * split_verification=absent recorded in MANIFEST2. Known limit:
     * a missing-middle set whose shards bear no split metadata at
     * all (e.g. [s1,s2] of the synth fixture) cannot be detected. */
    int split_verification_absent = 1;
    {
        int any_split = 0, all_split_no = 1;
        for (size_t s = 0; s < npaths; s++) {
            if (gs[s].has_split) {
                any_split = 1;
                if (gs[s].split_count != (int64_t)npaths) {
                    fprintf(stderr, "SC3Q1BPACK_REFUSE field=split_count shard=%zu got=%lld want=%zu\n",
                            s, (long long)gs[s].split_count, npaths);
                    return 2;
                }
                if (gs[s].split_tensors_count != (int64_t)gs[s].n_tensors &&
                    gs[s].split_tensors_count != (int64_t)total_parsed) {
                    fprintf(stderr, "SC3Q1BPACK_REFUSE field=split_tensors_count shard=%zu got=%lld own=%llu total=%llu\n",
                            s, (long long)gs[s].split_tensors_count,
                            (unsigned long long)gs[s].n_tensors, (unsigned long long)total_parsed);
                    return 2;
                }
            } else all_split_no = 0;
        }
        split_verification_absent = !any_split;
        if (any_split) {
            /* present bearers: split_no in [0,npaths), unique */
            for (size_t s = 0; s < npaths; s++) {
                if (!gs[s].has_split) continue;
                if (gs[s].split_no < 0 || gs[s].split_no >= (int64_t)npaths) {
                    fprintf(stderr, "SC3Q1BPACK_REFUSE field=split_no shard=%zu got=%lld range=[0,%zu)\n",
                            s, (long long)gs[s].split_no, npaths);
                    return 2;
                }
                for (size_t o = s + 1; o < npaths; o++) {
                    if (gs[o].has_split && gs[o].split_no == gs[s].split_no) {
                        fprintf(stderr, "SC3Q1BPACK_REFUSE field=split_no_dup shards=%zu,%zu split_no=%lld\n",
                                s, o, (long long)gs[s].split_no);
                        return 2;
                    }
                }
            }
        }
        if (any_split && all_split_no) {
            for (size_t s = 0; s < npaths; s++) {
                if (gs[s].split_no != (int64_t)s) {
                    fprintf(stderr, "SC3Q1BPACK_REFUSE field=split_no shard=%zu got=%lld want=%zu (list-order)\n",
                            s, (long long)gs[s].split_no, s);
                    return 2;
                }
            }
        }
    }
    /* selection + sizing */
    ent_t *ents = NULL; size_t nents = 0, capents = 0;
    uint64_t pack_total = 0, n_excluded = 0;
    for (size_t s = 0; s < npaths; s++) {
        for (uint64_t i = 0; i < gs[s].n_tensors; i++) {
            sc3_tensor_t *t = &gs[s].tensors[i];
            if (nprefs) {
                int keep = 0;
                for (size_t p = 0; p < nprefs; p++)
                    if (!strncmp(t->name, prefs[p], strlen(prefs[p]))) { keep = 1; break; }
                if (!keep) continue;
            }
            if (nents == capents) { capents = capents ? capents * 2 : 64; ents = realloc(ents, capents * sizeof *ents); }
            ent_t *e = &ents[nents++];
            memset(e, 0, sizeof *e);
            e->shard = (int)s; e->t = t; e->mode = 0xFFFFFFFFu;
            uint32_t mode = 0;
            char why[64] = "unmapped_type";
            int mapped = (sc3_pack_mode_for_type(t->type_id, t->ndims, &mode) == 0);
            if (t->ndims == 3) { e->R = t->dims[1]; e->K = t->dims[0]; e->n_slices = t->dims[2]; }
            else if (t->ndims == 2) { e->R = t->dims[1]; e->K = t->dims[0]; e->n_slices = 1; }
            else if (t->ndims == 1) { e->R = t->dims[0]; e->K = 1; e->n_slices = 1; }
            else { e->R = 0; e->K = 0; e->n_slices = 1; }
            e->slice_R = e->R; e->slice_K = e->K;
            if (mapped && mode_usable(mode, e->R, e->K, why, sizeof why)) {
                uint64_t slice_bytes = 0, nt2 = 0, rp2 = 0;
                if (mode == SC3_MODE_RAW_1D) {
                    e->pack_nbytes = t->nbytes;
                } else if (mode == 510) {
                    uint64_t Rp = ((e->R + 7) / 8) * 8;
                    e->pad_rows = Rp - e->R;
                    e->pack_nbytes = Rp * (e->K + (e->K / 32) * 2ull) * e->n_slices;
                } else {
                    if (sc3_blob_bytes_checked(e->slice_R, e->slice_K, mode, 8, &slice_bytes, &nt2, &rp2)) {
                        snprintf(why, sizeof why, "sizing_failed");
                        mapped = 0;
                    } else {
                        e->pack_nbytes = slice_bytes * e->n_slices;
                        uint64_t Rp = ((e->slice_R + 7) / 8) * 8;
                        e->pad_rows = (mode == 510) ? (Rp - e->R) : 0;
                    }
                }
                if (mapped) {
                    e->mode = mode;
                    e->pack_offset = pack_total;
                    pack_total += e->pack_nbytes;
                }
            }
            if (!mapped || e->mode == 0xFFFFFFFFu) {
                /* unmapped: refuse in all-tensors mode; record in prefix mode */
                e->mode = 0xFFFFFFFFu;
                snprintf(e->why, sizeof e->why, "%s", why);
                n_excluded++;
                if (!nprefs) {
                    fprintf(stderr, "SC3Q1BPACK_REFUSE field=unmapped_tensor tensor=%s type=%u ndims=%u why=%s\n",
                            t->name, t->type_id, t->ndims, why);
                    return 2;
                }
            }
        }
    }

    /* disk preflight BEFORE creating output */
    {
        char parent[1600];
        snprintf(parent, sizeof parent, "%s", out_dir);
        char *slash = strrchr(parent, '/');
        if (slash && slash != parent) *slash = 0;
        else if (slash) slash[1] = 0;
        struct statvfs sv;
        if (statvfs(slash ? parent : ".", &sv)) return fail2("disk_floor", "statvfs_failed");
        uint64_t free_b = (uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize;
        /* N6 test hook (inert unless set by the launcher negative) */
        {
            const char *ov = getenv("SC3_FAKE_FREE_BYTES");
            if (ov && *ov) {
                char *end = NULL; errno = 0;
                unsigned long long v = strtoull(ov, &end, 10);
                if (errno == 0 && end != ov) free_b = (uint64_t)v;
            }
        }
        if (pack_total > free_b || pack_total > free_b - DISK_FLOOR_BYTES) {
            fprintf(stderr, "SC3Q1BPACK_REFUSE field=disk_floor need=%llu free=%llu floor=%llu\n",
                    (unsigned long long)pack_total, (unsigned long long)free_b,
                    (unsigned long long)DISK_FLOOR_BYTES);
            return 2;
        }
    }

    if (mkdir(out_dir, 0755)) return fail2("out_dir_mkdir", strerror(errno));
    char packpath[1700];
    snprintf(packpath, sizeof packpath, "%s/%s", out_dir, pack_file);
    int pfd = open(packpath, O_RDWR | O_CREAT | O_EXCL, 0644);
    if (pfd < 0) return fail2("pack_open", strerror(errno));
    if (pack_total && ftruncate(pfd, (off_t)pack_total)) return fail2("pack_truncate", strerror(errno));
    uint8_t *packmap = NULL;
    if (pack_total) {
        packmap = mmap(NULL, (size_t)pack_total, PROT_READ | PROT_WRITE, MAP_SHARED, pfd, 0);
        if (packmap == MAP_FAILED) return fail2("pack_mmap", strerror(errno));
    }
    /* mmap shards read-only */
    uint8_t **maps = calloc(npaths, sizeof *maps);
    for (size_t s = 0; s < npaths; s++) {
        int fd = open(paths[s], O_RDONLY);
        if (fd < 0) return fail2("shard_open", paths[s]);
        maps[s] = mmap(NULL, (size_t)gs[s].file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (maps[s] == MAP_FAILED) return fail2("shard_mmap", paths[s]);
    }
    for (size_t ei = 0; ei < nents; ei++) {
        ent_t *e = &ents[ei];
        if (e->mode == 0xFFFFFFFFu) continue;
        uint8_t *dst = packmap + e->pack_offset;
        const uint8_t *wq = maps[e->shard] + e->t->file_offset;
        uint32_t mode = e->mode;
        if (mode == SC3_MODE_RAW_1D) {
            memcpy(dst, wq, (size_t)e->t->nbytes);
        } else if (e->n_slices > 1) {
            uint64_t slice_native = e->t->nbytes / e->n_slices;
            uint64_t slice_pack = e->pack_nbytes / e->n_slices;
            for (uint64_t sl = 0; sl < e->n_slices; sl++) {
                const uint8_t *ws = wq + sl * slice_native;
                uint8_t *ds = dst + sl * slice_pack;
                if (mode == 647) sc3_write_blob_647(ds, ws, e->slice_R, e->slice_K, 8);
                else if (mode == 628) sc2_write_blob_628(ds, ws, (int)e->slice_R, (int)e->slice_K, 8);
                else if (mode == 510) sc3_write_blob_510(ds, ws, e->slice_R, e->slice_K);
                else return fail2("slice_mode", "unsupported 3-D mode");
            }
        } else if (mode == 628) sc2_write_blob_628(dst, wq, (int)e->R, (int)e->K, 8);
        else if (mode == 731) sc3_write_blob_731(dst, wq, e->R, e->K, 8);
        else if (mode == 670) sc3_write_blob_670(dst, wq, e->R, e->K, 8);
        else if (mode == 647) sc3_write_blob_647(dst, wq, e->R, e->K, 8);
        else if (mode == 650) sc3_write_blob_650(dst, wq, e->R, e->K, 8);
        else if (mode == 701) sc3_write_blob_701(dst, wq, e->R, e->K, 8);
        else if (mode == 702) sc2_write_blob_702(dst, (const float *)wq, (int)e->R, (int)e->K, 8);
        else if (mode == 510) sc3_write_blob_510(dst, wq, e->R, e->K);
        else return fail2("write_mode", "unsupported mode");
    }
    if (pack_total && msync(packmap, (size_t)pack_total, MS_SYNC)) return fail2("pack_msync", strerror(errno));
    for (size_t s = 0; s < npaths; s++) munmap(maps[s], (size_t)gs[s].file_size);
    if (pack_total) munmap(packmap, (size_t)pack_total);
    close(pfd);

    /* MANIFEST2 */
    char manpath[1700];
    snprintf(manpath, sizeof manpath, "%s/MANIFEST2.json", out_dir);
    FILE *mf = fopen(manpath, "wx");
    if (!mf) return fail2("manifest2_open", strerror(errno));
    fprintf(mf, "{\n  \"format\": \"sc3-q1b-manifest2/v1\",\n  \"pack_bytes\": %llu,\n  \"pack_file\": \"",
            (unsigned long long)pack_total);
    json_escape(mf, pack_file);
    fprintf(mf, "\",\n  \"shards\": [\n");
    for (size_t s = 0; s < npaths; s++) {
        fprintf(mf, "    {\"path\": \"");
        json_escape(mf, paths[s]);
        fprintf(mf, "\", \"split_no\": %lld, \"split_count\": %lld, \"split_tensors_count\": %lld, \"has_split\": %d, \"n_tensors\": %llu}%s\n",
                (long long)gs[s].split_no, (long long)gs[s].split_count,
                (long long)gs[s].split_tensors_count, gs[s].has_split ? 1 : 0,
                (unsigned long long)gs[s].n_tensors, s + 1 < npaths ? "," : "");
    }
    fprintf(mf, "  ],\n  \"split_verification\": \"%s\",\n  \"tensors\": [\n",
            split_verification_absent ? "absent" : "present");
    size_t first = 1;
    uint64_t n_written = 0;
    for (size_t ei = 0; ei < nents; ei++) {
        ent_t *e = &ents[ei];
        if (e->mode == 0xFFFFFFFFu) continue;
        const char *mname = (e->mode == SC3_MODE_RAW_1D) ? "RAW_1D" : sc3_mode_name(e->mode);
        fprintf(mf, "%s    {\"name\": \"", first ? "" : ",\n");
        /* fix comma placement: previous line already ended without comma;
         * we write leading comma handled by first flag below */
        json_escape(mf, e->t->name);
        fprintf(mf, "\", \"type_id\": %u, \"type_name\": \"%s\", \"ndims\": %u, \"dims\": [",
                e->t->type_id, type_name_of(e->t->type_id), e->t->ndims);
        for (uint32_t d = 0; d < e->t->ndims; d++)
            fprintf(mf, "%s%llu", d ? ", " : "", (unsigned long long)e->t->dims[d]);
        fprintf(mf, "], \"mode\": ");
        if (e->mode == SC3_MODE_RAW_1D) fprintf(mf, "\"RAW_1D\"");
        else fprintf(mf, "%u", e->mode);
        (void)mname;
        fprintf(mf, ", \"R\": %llu, \"K\": %llu, \"slice_R\": %llu, \"slice_K\": %llu, \"n_slices\": %llu, \"expert_stride_bytes\": %llu, \"pad_rows\": %llu, \"pack_offset\": %llu, \"pack_nbytes\": %llu, \"native_bytes\": %llu, \"shard_index\": %d, \"file_offset\": %llu}",
                (unsigned long long)e->R, (unsigned long long)e->K,
                (unsigned long long)e->slice_R, (unsigned long long)e->slice_K,
                (unsigned long long)e->n_slices,
                (unsigned long long)(e->n_slices ? e->pack_nbytes / e->n_slices : e->pack_nbytes),
                (unsigned long long)e->pad_rows,
                (unsigned long long)e->pack_offset,
                (unsigned long long)e->pack_nbytes,
                (unsigned long long)e->t->nbytes,
                e->shard,
                (unsigned long long)e->t->file_offset);
        first = 0;
        n_written++;
    }
    fprintf(mf, "\n  ],\n  \"excluded\": [\n");
    first = 1;
    for (size_t ei = 0; ei < nents; ei++) {
        ent_t *e = &ents[ei];
        if (e->mode != 0xFFFFFFFFu) continue;
        fprintf(mf, "%s    {\"name\": \"", first ? "" : ",\n");
        json_escape(mf, e->t->name);
        fprintf(mf, "\", \"type_id\": %u, \"type_name\": \"%s\", \"why\": \"%s\"}",
                e->t->type_id, type_name_of(e->t->type_id), e->why);
        first = 0;
    }
    fprintf(mf, "\n  ]\n}\n");
    fclose(mf);
    uint64_t n_included = 0;
    for (size_t ei = 0; ei < nents; ei++) if (ents[ei].mode != 0xFFFFFFFFu) n_included++;
    printf("SC3Q1BPACK_OK tensors=%llu excluded=%llu pack_bytes=%llu\n",
           (unsigned long long)n_included, (unsigned long long)n_excluded,
           (unsigned long long)pack_total);
    (void)n_written;
    return 0;
}
