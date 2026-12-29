// The extensions of the user's own Pi: which there are, which of them hexed's Pi loads, and the list in which the user chooses.
#pragma once
#include "settings.h"
#include <functional>

namespace hexed {

void replace_file(const std::string & path, const std::string & text); // written beside it first; a link in this place is replaced, not followed
std::string real(const std::string & p);
bool inside(const std::string & p, const std::string & folder);

struct OwnExtensions {
    struct Item { std::string id, name; bool package = true, on = true; json entry; }; // id: as the user's own Pi names it, without a version; entry: for hexed's settings, with a full path
    std::vector<Item> items; json always = json::array(); /* built-in ones, as the user has set them */ std::vector<std::string> read, left_out; // files the sandbox has to show; what cannot be loaded
    size_t count() const;
};
OwnExtensions own_extensions(); // with what the user has chosen to skip
void save_skipped(const OwnExtensions & own, const std::string & path);

json read_pi_settings(const std::string & path); // {} if there are none. Commands in the sandbox can write there: refuses anything but a regular file
void merge_extensions(json & settings, const OwnExtensions & own); // beside what the user wrote there; replaces what hexed added last time

// The list on this terminal: true if the user has saved, own.items then says what is on.
bool choose_extensions(OwnExtensions & own, const std::function<bool()> & over);
// The same out of the menu after Pi: also saves, and changes the settings of the Pi that runs here. Says in a few words what came of it. place: from extension_place()
std::string extension_place(const OwnExtensions & own, const std::string & settings); // "" if there are none
std::string choose_at(const std::string & place, const std::function<bool()> & over);

int run_extensions(const std::vector<std::string> & args); // hexed extensions

} // namespace hexed
