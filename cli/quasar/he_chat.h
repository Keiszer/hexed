/* Chat prompts: a Jinja chat template (the model's own or the user's) rendered with llama.cpp's Jinja engine (vendor-jinja/) and turned into tokens.
 * Text from outside (messages, tools, variables) never becomes a control token, whatever the template does with it: control markers in it are
 * broken up before the template sees them. The template's own work is limited in time, memory and depth. */
#pragma once
#include "he_vocab.h"
#ifdef __cplusplus
extern "C" {
#endif
struct he_chat {
    const char *tmpl;        /* template text */
    const char *system;      /* or NULL */
    const char *user; size_t user_n;
    const char *messages;    /* JSON array of messages instead of system and user, or NULL */
    const char *effort;      /* reasoning effort, or NULL for the template's default; "off" also sets enable_thinking=false */
    const char *vars;        /* JSON object with extra template variables, or NULL; these win over effort */
    const char *tools;       /* JSON array of tools, or NULL */
};
/* Token count, or -needed when out is too small, or INT32_MIN with a message. *text (optional): the rendered prompt, to be freed. */
int32_t he_chat_encode(const he_vocab *v, const struct he_chat *c, uint32_t *out, int32_t cap, char **text, char *err, size_t err_cap);
#ifdef __cplusplus
}
#endif
