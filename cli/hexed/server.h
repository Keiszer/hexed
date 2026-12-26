#pragma once
#include "settings.h"
namespace hexed {
int run_server(Command mode, const std::vector<std::string> & args);
// {"running": ..., "status": ...} of the server that is running, or not
// folder: where its lock is, or empty: the usual place
json running_status(const std::string & folder = "");
int run_status(const std::vector<std::string> & args);
int run_stop(const std::vector<std::string> & args);
}
