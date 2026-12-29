/* he_talk.h: talking to hexed (cli/hexed/engine_protocol.h), the same for every engine program (he_serve.h, ../steps/steps_serve.h). Expects before it: hx.fd, hx.end and g_stop. */
#ifndef HE_TALK_H
#define HE_TALK_H
#include <poll.h>
#include <pthread.h>
#include "engine_protocol.h"
void *hx_sampler_new(const struct hx_generate *g, const uint32_t *prompt); int64_t hx_sampler_pick(void *s, float *row, uint32_t n, const float *highest); void hx_sampler_accept(void *s, uint32_t id); void hx_sampler_free(void *s); /* cli/hexed/engine_sampler.cpp */

static pthread_mutex_t hx_lock = PTHREAD_MUTEX_INITIALIZER; /* a message goes out as a whole */
static int hx_out(uint32_t type, uint64_t id, const void *a, size_t an, const void *b, size_t bn) { pthread_mutex_lock(&hx_lock); const int e = hx_send(hx.fd, type, id, a, an, b, bn); pthread_mutex_unlock(&hx_lock); return e; }
/* 1: this request is to end. The server says nothing else during one */
static int hx_stopped(uint64_t id) {
    struct pollfd p = { hx.fd, POLLIN, 0 }; struct hx_head h; char skip[4096];
    while (!hx.end && poll(&p, 1, 0) > 0) {
        if (hx_read(hx.fd, &h, sizeof h)) { hx.end = 1; break; }
        for (uint32_t k = h.bytes; k; ) { const uint32_t w = k < sizeof skip ? k : (uint32_t)sizeof skip; if (hx_read(hx.fd, skip, w)) { hx.end = 1; break; } k -= w; }
        if (h.type == HX_QUIT) hx.end = 1;
        if (h.type == HX_CANCEL && h.request == id) return 1;
    }
    return hx.end || g_stop;
}
static int hx_done(uint64_t id, struct hx_done d, const char *text) { return hx_out( HX_DONE, id, &d, sizeof d, text, text ? strlen(text) : 0); }
#endif
