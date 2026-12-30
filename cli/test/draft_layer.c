/* draft_layer.c: what cli/model_info.c says about draft layers (MTP) in real files. FILE [MODEL ...]: what FILE holds, and which models its draft layer fits. gcc -O1 -Icli -o t cli/test/draft_layer.c cli/model_info.c */
#include <stdio.h>
#include "model_info.h"
static struct model_info a, b;
int main(int c, char **v) { char e[400]; if (mi_read(v[1], &a, e, sizeof e)) { puts(e); return 1; } mi_print(&a, stdout); printf("draft: %d, eh %u x %u, parts %x, odd %d %s, out %u map %u, strays %d %s, run %d\n", mi_draft_in(&a), a.draft.eh.k, a.draft.eh.r, a.draft.part, a.draft.odd, a.draft.odd_name, a.draft.out.r, a.draft.map.k, a.strays, a.stray, a.run);
    for (int i = 2; i < c; i++) { if (mi_read(v[i], &b, e, sizeof e)) { puts(e); continue; } int f = mi_draft_fits(&a, &b, e, sizeof e); printf("  for %s: %s %s\n", v[i], f ? "FITS" : "no:", e); } }
