/* How the server and an engine process talk: over one socket, whose number the engine gets in HEXED_ENGINE_FD. Plain C, for both sides.
 * Every message is a head and its bytes. The engine answers one request at a time; when the socket closes, it ends.
 *
 * Start:    the engine loads its model and sends READY, or FAILED with a text for people; LOADING in between, as often as it likes.
 * Request:  GENERATE -> READING (after every prompt batch), TOKENS (one or more at a time), DONE. CANCEL ends it early, seen at the
 *           latest after the current batch or token; DONE comes in any case. FORGET empties a slot.
 * A slot holds one conversation. The engine keeps what the new prompt has in common with the slot, as far as it can go back, and reads the rest. */
#pragma once
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define HX_VERSION 1u
#define HX_MOST_BYTES (64u << 20)

enum { HX_LOADING = 1, HX_READY, HX_FAILED, HX_READING, HX_TOKENS, HX_DONE, HX_BUSY, HX_NOTE, /* from the engine; HX_NOTE: a line for people, while it loads */ HX_GENERATE = 32, HX_CANCEL, HX_FORGET, HX_QUIT /* to the engine */ };
enum { HX_END = 1, HX_LENGTH, HX_CANCELLED, HX_ERROR }; /* why an answer ended: the model ended it, as long as allowed, cancelled, a failure */

struct hx_head { uint32_t type, bytes; uint64_t request; };
struct hx_loading { uint32_t done, total; };                             /* any unit */
struct hx_ready { uint32_t version, vocab, context, slots, batch, aside; }; /* aside: 1 + the tokens of the longest conversation for which there is memory now to put it aside for another one; 0: not known */
struct hx_reading { uint32_t reused, done, total, pad; };                /* tokens of the prompt, done includes the reused ones */
struct hx_busy { uint32_t busy_us, span_us; };                            /* how long the NPU worked within the last span; now and then during a request */
struct hx_done { uint32_t why, prompt, reused, made; double read_ms, answer_ms; }; /* with HX_ERROR a text for the log follows */
struct hx_generate { /* then the prompt's tokens, uint32_t each */
    uint32_t slot, tokens, most, pad;                                    /* most: longest answer */
    double temp, top_p, min_p, repeat_penalty, presence_penalty;
    int32_t top_k, repeat_last_n; uint64_t seed;
};
struct hx_forget { uint32_t slot, pad; };

/* 0: sent; -1: the other side is gone. */
static inline int hx_send(int fd, uint32_t type, uint64_t request, const void *a, size_t an, const void *b, size_t bn) {
    const struct hx_head h = { type, (uint32_t)(an + bn), request }; const struct { const void *p; size_t n; } part[3] = { { &h, sizeof h }, { a, an }, { b, bn } };
    for (int i = 0; i < 3; i++) for (size_t at = 0; at < part[i].n;) {
        const ssize_t k = send(fd, (const char *)part[i].p + at, part[i].n - at, MSG_NOSIGNAL | (i < 2 ? MSG_MORE : 0));
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return -1;
        at += (size_t)k;
    }
    return 0;
}
static inline int hx_read(int fd, void *p, size_t n) {
    for (size_t at = 0; at < n;) { const ssize_t k = recv(fd, (char *)p + at, n - at, 0); if (k < 0 && errno == EINTR) continue; if (k <= 0) return -1; at += (size_t)k; }
    return 0;
}
