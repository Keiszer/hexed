/* sizes_get (he_wait.h): how long a check of 2 to 8 tokens will take, from sizes seen before. gcc -O2 -Icli/quasar sizes_test.c; ./a.out LOG...: also how many steps of real answers (recorded texts: position, drafted, kept) have an estimate, by size alone and with the others */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../he_wait.h"
static int bad; static void ok(int c, const char *w) { printf("%s: %s\n", c ? "ok" : "FAIL", w); bad += !c; }
static const double T[9] = { 0, 0, 17000, 18700, 20100, 22500, 23600, 26700, 30700 };
static struct he_sizes know(int a, int b) { struct he_sizes s; memset(&s, 0, sizeof s); for (int i = 0; i < 4; i++) { if (a) est_put(&s.e[a], T[a], 0); if (b) est_put(&s.e[b], T[b], 0); } return s; }
int main(int c, char **v) {
    struct he_sizes s = know(0, 0); ok(sizes_get(&s, 4) == 0, "nothing known, no estimate");
    int in = 1; for (int a = 2; a < 9; a++) for (int b = a; b < 9; b++) for (unsigned m = 2; m < 9; m++) { s = know(a, b); const double e = sizes_get(&s, m); in &= e > .85 * T[m] && e <= T[m]; } ok(in, "from one or two known sizes: never above the true time, at most 15 % below");
    s = know(3, 0); ok(sizes_get(&s, 1) == 0 && sizes_get(&s, 0) == 0, "a single token has its own estimate elsewhere");
    s = know(3, 0); double was = sizes_get(&s, 5); sizes_put(&s, 5, 15000, 1); double now = sizes_get(&s, 5); ok(now > .87 * was && now < .89 * was, "a guess that was too long: 12 % less next time"); was = now; sizes_put(&s, 5, 15000, 1); now = sizes_get(&s, 5); ok(now < .89 * was && now > 0, "and again"); for (int i = 0; i < 8; i++) { (void)sizes_get(&s, 5); sizes_put(&s, 5, 15000, 0); } ok(sizes_get(&s, 5) == 15000, "after eight times of its own only these count");
    s = know(3, 5); (void)sizes_get(&s, 5); sizes_put(&s, 5, T[5], 1); ok(sizes_get(&s, 5) == .88 * T[5] && sizes_get(&s, 3) == T[3], "own times are not forgotten after a long sleep, other sizes stay as they are");
    for (int i = 1; i < c; i++) { FILE *f = fopen(v[i], "r"); if (!f) return 2; char l[4096]; unsigned p, d, k; int n = 0, own = 0, all = 0; memset(&s, 0, sizeof s); while (fgets(l, sizeof l, f)) if (sscanf(l, "%u %u %u", &p, &d, &k) == 3 && d) { const unsigned m = d + 1 > 8 ? 8 : d + 1; n++; own += est_get(&s.e[m]) > 0; all += sizes_get(&s, m) > 0; est_put(&s.e[m], T[m], 0); } fclose(f); if (n) printf("%s: %d checks, an estimate for %d, now for %d\n", strrchr(v[i], '/') ? strrchr(v[i], '/') + 1 : v[i], n, own, all); }
    printf("%s sizes\n", bad ? "FAIL" : "PASS"); return !!bad; }
