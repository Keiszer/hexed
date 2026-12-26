// Two halves of one terminal window, made with tmux: Pi on the left, a sidebar with the tabs Monitor and Terminal on the right.
#pragma once
#include <string>
#include <vector>

namespace hexed {

struct Sidebar {
    std::string folder;                       // for sockets and settings; ours alone, inside the folder with the server's lock
    std::vector<std::string> pi, terminal;    // the commands of the left side and of the Terminal tab
    bool wide = true;                         // room for both sides; otherwise it starts hidden
};
bool have_tmux();
// Prepares the folder and gives the command to run on the terminal. It ends when Pi ends.
std::vector<std::string> sidebar_command(const Sidebar & s);
// Pi's exit code, or -1 if the sidebar never ran. Ends what is left of it.
int sidebar_result(const std::string & folder);
// What runs in a pane: hexed --pane FOLDER NAME
int run_pane(const std::vector<std::string> & args);
// hexed monitor
int run_monitor(const std::vector<std::string> & args);

} // namespace hexed
