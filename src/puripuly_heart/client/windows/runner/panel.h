#pragma once

#include <openvr.h>
#include <windows.h>

#include <string>
#include <vector>

int RunPanel(vr::IVRSystem& system, vr::IVROverlay& overlays, HANDLE owner,
             HANDLE server, const std::vector<std::string>& arguments);
