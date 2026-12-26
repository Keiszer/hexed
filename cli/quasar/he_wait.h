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
static void est_put(struct he_est *e, double took, int late) { if (late) { e->n = 0; return; } e->v[e->n % 8] = took; if (++e->n >= 16) e->n -= 8; }
static double est_sleep(double m) { return m > 400 ? m - (m * .04 > 300 ? m * .04 : 300) : 0; }  /* us after the start: begin to watch */
static double est_watch(double m) { return m * 1.1 + 500; }                                        /* and give up watching, wait asleep */
#endif
