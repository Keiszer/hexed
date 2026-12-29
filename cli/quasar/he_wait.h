#ifndef HE_WAIT_H
#define HE_WAIT_H
/* How long to sleep before watching for something that takes about as long every time. The shortest of the last 8 waits counts, so a single long one
 * (another session still loading, a hiccup) is forgotten at once; and when it had already happened at wake-up, we slept too long: start over. */
struct he_est { double v[8]; unsigned n; };
static double est_get(const struct he_est *e) { double m = 0; if (e->n < 3) return 0; /* the first wait may include loading, the second a slow first token */
    /* And at the start the newest two have to agree. With many sessions the first token is slow, everybody would sleep as long for the next one, and so make it slow, too:
     * with eight sessions the first eight tokens took 200 to 430 ms each instead of 28 */
    if (e->n < 4) { const double x = e->v[e->n - 1], y = e->v[e->n - 2]; if (x > y * 1.25 || y > x * 1.25) return 0; }
    for (unsigned i = 0; i < 8 && i < e->n; i++) if (!i || e->v[i] < m) m = e->v[i];
    return m; } /* 0: not known, do not sleep */
static unsigned est_slept, est_puts; /* for the log: slept too long, of all waits */
static void est_put(struct he_est *e, double took, int late) { est_puts++; if (late) { est_slept++; e->n = 0; return; } e->v[e->n % 8] = took; if (++e->n >= 16) e->n -= 8; }
static double est_sleep(double m) { return m > 400 ? m - (m * .04 > 300 ? m * .04 : 300) : 0; }  /* us after the start: begin to watch */
static double est_watch(double m) { return m * 1.1 + 500; }                                        /* and give up watching, wait asleep */
/* Checks of 2 to 8 tokens: a size that is not known yet from those that are. SIZE: how long a check takes on the NPU by its size (medians of 2026-12-27, ms); between two known sizes only the
 * shape between them counts, beside a single one the ratio. 4 % less than that, so that one rather watches too long than sleeps too long. After a sleep that was too long the size is not forgotten, as in
 * est_put, but taken for 12 % shorter until eight times of its own have come: checks take as long as their experts happen to, and with every tenth one early half of them had no estimate */
struct he_sizes { struct he_est e[9]; double said; };
static double sizes_get(struct he_sizes *s, unsigned m) {
    static const double SIZE[9] = { 0, 0, 33.9, 37.4, 40.3, 45.0, 47.1, 53.5, 61.4 }; const double own = est_get(&s->e[m]); if (own > 0 || m < 2 || m > 8) return s->said = own;
    unsigned a = m, b = m; double x = 0, y = 0; while (a > 2 && x <= 0) x = est_get(&s->e[--a]); while (b < 8 && y <= 0) y = est_get(&s->e[++b]);
    const double v = x > 0 && y > 0 ? x + (y - x) * (SIZE[m] - SIZE[a]) / (SIZE[b] - SIZE[a]) : x > 0 ? x * SIZE[m] / SIZE[a] : y > 0 ? y * SIZE[m] / SIZE[b] : 0; return s->said = v * .96; }
static void sizes_put(struct he_sizes *s, unsigned m, double took, int late) {
    struct he_est *const e = &s->e[m]; if (!late || s->said <= 0) { est_put(e, took, late); return; }
    est_puts++; est_slept++; for (int i = 0; i < 8; i++) e->v[i] = s->said * .88; e->n = 8; }
#endif
