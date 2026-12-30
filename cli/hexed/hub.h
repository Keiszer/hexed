// Files of a model repository on Hugging Face: what there is, choosing among it, and fetching it whole. Used by summon, later by brew --hf.
#pragma once
#include "options.h"
#include <atomic>
#include <cstdint>

namespace hexed {

struct RepoFile { // sha256: large files; git: the Git number of small ones; to: another name here than in the repository
    std::string name; uint64_t size = 0; std::string sha256, git, to;
    const std::string & place() const { return to.empty() ? name : to; }
};
struct Repo {
    std::string id, revision, commit; bool gated = false; std::vector<RepoFile> files;
    std::string own;            // the name as Hugging Face writes it
    std::string base, relation; // the model it was made from, by its own account, and how: "quantized", "finetune", "adapter", "drafter", ...
    bool drafter = false;
};
struct Group { // one model, whole or in parts
    std::string name, type;                  // without the numbers of the parts; type: "Q4_K_M", or empty
    std::vector<RepoFile> files; uint64_t bytes = 0; bool beside = false, whole = true; // beside: not a model itself (mmproj, matrix, engram table, draft)
};

void check_repo_name(const std::string & id);
std::string type_in_name(const std::string & file);
std::vector<Group> groups_of(const Repo & r);
std::string listing(const Repo & r);
// The files for --target. Nothing or more than one thing fits: a Refusal with the list.
std::vector<RepoFile> choose(const Repo & r, const std::string & target);

// --hf-token, HF_TOKEN, or the file of Hugging Face's own programs; "-" asks for it. Empty: none.
std::string find_token(const std::string & option);

struct Interrupted {};
extern std::atomic<bool> interrupted;

class Hub {
  public:
    explicit Hub(const std::string & token);
    ~Hub();
    Repo look(const std::string & id, const std::string & revision);
    // Only what a repository says about itself. False: it cannot be asked (gone, private, no line).
    bool about(const std::string & id, Repo & r);
    enum Result { FETCHED, THERE };
    // Bytes that still have to come, for the check of the disk.
    static uint64_t missing(const RepoFile & f, const std::string & folder);
    Result fetch(const Repo & r, const RepoFile & f, const std::string & folder);
  private:
    struct Answer { long status = 0; std::string error, code, message, text; };
    std::string token, base; void * curl;
    Answer get(const std::string & url, uint64_t from, const std::function<bool(const char *, size_t)> & sink);
    [[noreturn]] void explain(const Answer & a, const std::string & id, const std::string & what) const;
};

} // namespace hexed
