#include <flutter/dart_project.h>
#include <flutter/flutter_view_controller.h>
#include <shobjidl.h>
#include <windows.h>

#include <algorithm>
#include <cwctype>
#include <filesystem>
#include <string>
#include <string_view>

#include "app_window.h"
#include "dashboard.h"
#include "frame_pacing.h"
#include "utils.h"

namespace {

constexpr char kCaptionsCommand[] = "run-desktop-overlay";

std::wstring InstanceKey(const std::vector<std::string> &arguments) {
  constexpr std::string_view kOption = "--config";
  std::wstring config;
  for (size_t index = 0; index < arguments.size(); ++index) {
    const std::string &argument = arguments[index];
    if (argument == kOption && index + 1 < arguments.size()) {
      config = Utf16FromUtf8(arguments[index + 1]);
      break;
    }
    if (argument.rfind("--config=", 0) == 0) {
      config = Utf16FromUtf8(argument.substr(kOption.size() + 1));
      break;
    }
  }
  if (config.empty()) {
    wchar_t folder[MAX_PATH];
    const DWORD length =
        ::GetEnvironmentVariableW(L"LOCALAPPDATA", folder, MAX_PATH);
    config = std::wstring(folder, length < MAX_PATH ? length : 0) +
             L"\\puripuly-heart\\settings.json";
  }
  std::error_code error;
  const auto full = std::filesystem::absolute(config, error);
  config = error ? config : full.lexically_normal().wstring();
  std::transform(config.begin(), config.end(), config.begin(), std::towlower);
  uint64_t hash = 14695981039346656037ull;
  for (const wchar_t character : config) {
    hash = (hash ^ character) * 1099511628211ull;
  }
  return L"PuriPulyHeart." + std::to_wstring(hash);
}

}  // namespace

int APIENTRY wWinMain(_In_ HINSTANCE instance, _In_opt_ HINSTANCE previous,
                      _In_ wchar_t *command_line, _In_ int show_command) {
  if (!::AttachConsole(ATTACH_PARENT_PROCESS) && ::IsDebuggerPresent()) {
    CreateAndAttachConsole();
  }
  std::vector<std::string> arguments = GetCommandLineArguments();
  const auto mode = arguments.empty() ? std::string() : arguments.front();
  if (mode == "run-dashboard") {
    ::CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const int result = RunDashboard(arguments);
    ::CoUninitialize();
    return result;
  }
  if (mode == "register-steamvr" || mode == "unregister-steamvr" ||
      mode == "enable-steamvr" || mode == "disable-steamvr" ||
      mode == "steamvr-status") {
    return SteamStartup(mode);
  }
  const bool automatic = mode == "--steamvr";
  if (automatic && SteamStartup("steamvr-status") != 0) return EXIT_SUCCESS;
  const bool captions =
      !arguments.empty() && arguments.front() == kCaptionsCommand;

  HANDLE only = nullptr;
  UINT activate = 0;
  if (!captions) {
    const std::wstring key = InstanceKey(arguments);
    activate = ::RegisterWindowMessageW((key + L".Activate").c_str());
    only = ::CreateMutexW(nullptr, FALSE, (L"Local\\" + key).c_str());
    if (only != nullptr && ::GetLastError() == ERROR_ALREADY_EXISTS) {
      if (!automatic) {
        ::AllowSetForegroundWindow(ASFW_ANY);
        ::SendNotifyMessageW(HWND_BROADCAST, activate, 0, 0);
      }
      ::CloseHandle(only);
      return EXIT_SUCCESS;
    }
  }
  if (FAILED(::SetCurrentProcessExplicitAppUserModelID(
          L"com.salee.PuriPulyHeart"))) {
    return EXIT_FAILURE;
  }
  ::CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
  SteadyFrames();

  flutter::DartProject project(L"data");
  project.set_dart_entrypoint_arguments(std::move(arguments));
  {
    AppWindow window(project,
                     captions ? WindowKind::kCaptions : WindowKind::kApp, only,
                     activate);
    if (!window.Create()) {
      return EXIT_FAILURE;
    }
    ::MSG message;
    while (::GetMessageW(&message, nullptr, 0, 0)) {
      ::TranslateMessage(&message);
      ::DispatchMessageW(&message);
    }
  }
  ::CoUninitialize();
  return EXIT_SUCCESS;
}
