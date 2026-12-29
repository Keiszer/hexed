// Turns the tokens of an answer into what a client gets: reasoning, text and tool calls.
#pragma once
#include "settings.h"
#include "../quasar/he_vocab.h"

namespace hexed {

struct ToolCall { std::string id, name, arguments; }; // arguments: a JSON object as text

struct Delta {
    std::string reasoning, text;
    std::vector<ToolCall> calls;
    bool empty() const { return reasoning.empty() && text.empty() && calls.empty(); }
};

// The tokens that structure an answer, or -1 where the model has none. Found by the vocabulary, not by the model's name.
struct Markers {
    int64_t think = -1, think_end = -1, call = -1, call_end = -1;
    std::string call_text, call_end_text;
    bool named = false; // the reasoning begins with a line that says what it is: <|channel>thought
    int64_t start = -1, message = -1, eom = -1; // an answer of several messages, each to somebody: <|start|>assistant to=self<|message|>...<|eom|>
    explicit Markers(const he_vocab * v);
};

class Answer {
  public:
    // tools: the request's list, for the types of arguments; empty: tool calls stay text. prompt: tells whether the answer starts inside the reasoning.
    Answer(const he_vocab * v, const Markers & m, const json & tools, std::vector<std::string> stop, const std::vector<uint32_t> & prompt);
    // Without markers: everything is text, for plain completions.
    Answer(const he_vocab * v, std::vector<std::string> stop);

    Delta take(uint32_t token);
    // What was still held back. Call once, after the last token.
    Delta finish();
    bool stopped() const { return stop_hit; }  // a stop text appeared; nothing after it is given out
    bool called() const { return calls > 0; }

  private:
    const he_vocab * v; Markers m; json tools; std::vector<std::string> stop;
    enum { TEXT, REASONING, CALL, HEADER } in = TEXT, before_call = TEXT;
    bool plain = false, stop_hit = false, any_text = false, any_reasoning = false;
    bool label = false;  // the line that names the reasoning is still to come
    bool bare = false, bare_call = false; // calls have no marker: an answer that begins with { may be one; it is held back to the end
    std::string header;  // to whom the next message goes
    int calls = 0;
    std::string dropped; // blanks left out in front of a call, given out after all if it is none
    std::string bytes, held, call; // an unfinished character; text that may turn out to be a stop text or trailing blank lines; the call so far
    void put(const std::string & piece, Delta & d);
    void release(Delta & d, bool all, bool drop_blanks);
    void leave(Delta & d, bool drop);
    void end_call(Delta & d);
    void addressed();
};

// One tool call in the form <function=name><parameter=key>value</parameter></function> or {"name": ..., "arguments": {...}}.
// false: it is neither; nothing is guessed.
bool parse_tool_call(const std::string & text, const json & tools, ToolCall & out);
// One or more calls between a model's markers, in those forms or as call:name{key:<|"|>text<|"|>,n:1}, [name(key="text", n=1), ...] or <x:invoke name="name"><x:parameter name="key">text</x:parameter></x:invoke>.
bool parse_tool_calls(const std::string & text, const json & tools, std::vector<ToolCall> & out);

std::string random_id(const char * prefix);

} // namespace hexed
