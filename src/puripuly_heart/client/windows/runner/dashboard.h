#pragma once

#include <windows.h>

#include <string>
#include <vector>

int RunDashboard(const std::vector<std::string>& arguments);
int SteamStartup(const std::string& action);
HANDLE LaunchDashboard(const std::vector<std::string>& arguments);
