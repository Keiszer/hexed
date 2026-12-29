// Two halves of one terminal window, made with tmux: Pi on the left, a sidebar with the tabs Monitor and Terminal on the right.
#pragma once
#include <functional>
#include <string>
#include <vector>

namespace hexed {

struct Sidebar {
    std::string folder;                       // for sockets and settings; ours alone, inside the folder with the server's lock
    std::vector<std::string> pi, terminal;    // the commands of the left side and of the Terminal tab
    std::vector<std::string> again, pick;     // for the menu after Pi: Pi in a new session, Pi with its session picker. Empty: no menu
    std::string place;                        // for the list of extensions in that menu; empty: none
    int columns = 80;                         // of the terminal
};
bool have_tmux();
// The sidebar needs this many columns. Where that is more than half of the window there is none; Alt+S then goes to Pi, which shows a few lines above its input.
inline constexpr int SIDE_LEAST = 40;
// After Pi has ended, on its terminal: what now? Asks until there is an answer; over() ends it as CLOSE.
enum After { AGAIN, PICK, CLOSE };
After after_pi(int code, const std::function<bool()> & over, const std::string & place);
// Prepares the folder and gives the command to run on the terminal. It ends when Pi ends.
std::vector<std::string> sidebar_command(const Sidebar & s);
// For a Pi that was killed and could not tidy up: leaves its screen, shows the cursor, switches off mouse, paste and key modes.
inline constexpr const char * TIDY = "\x1b[?1049l\x1b[?25h\x1b[?2004l\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[<u\x1b[>4;0m\x1b[0m\r\n";
// Pi's exit code, or -1 if the sidebar never ran. Ends what is left of it.
int sidebar_result(const std::string & folder);
// What runs in a pane: hexed --pane FOLDER NAME
int run_pane(const std::vector<std::string> & args);
// hexed monitor
int run_monitor(const std::vector<std::string> & args);

} // namespace hexed
