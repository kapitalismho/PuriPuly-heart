#include <flutter/dart_project.h>
#include <flutter/flutter_view_controller.h>
#include <shobjidl.h>
#include <windows.h>

#include <algorithm>
#include <cwctype>
#include <filesystem>
#include <string>

#include "app_window.h"
#include "utils.h"

namespace {

constexpr char kCaptionsCommand[] = "run-desktop-overlay";

std::wstring InstanceKey(const std::vector<std::string> &arguments) {
  std::wstring config;
  for (size_t index = 0; index + 1 < arguments.size(); ++index) {
    if (arguments[index] == "--config") {
      config = Utf16FromUtf8(arguments[index + 1]);
    }
  }
  if (!config.empty()) {
    std::error_code error;
    const auto full = std::filesystem::absolute(config, error);
    config = error ? config : full.lexically_normal().wstring();
    std::transform(config.begin(), config.end(), config.begin(), std::towlower);
  }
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
  const bool captions =
      !arguments.empty() && arguments.front() == kCaptionsCommand;

  HANDLE only = nullptr;
  UINT activate = 0;
  if (!captions) {
    const std::wstring key = InstanceKey(arguments);
    activate = ::RegisterWindowMessageW((key + L".Activate").c_str());
    only = ::CreateMutexW(nullptr, FALSE, (L"Local\\" + key).c_str());
    if (only != nullptr && ::GetLastError() == ERROR_ALREADY_EXISTS) {
      ::AllowSetForegroundWindow(ASFW_ANY);
      ::SendNotifyMessageW(HWND_BROADCAST, activate, 0, 0);
      ::CloseHandle(only);
      return EXIT_SUCCESS;
    }
  }
  if (FAILED(::SetCurrentProcessExplicitAppUserModelID(
          L"com.salee.PuriPulyHeart"))) {
    return EXIT_FAILURE;
  }
  ::CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);

  flutter::DartProject project(L"data");
  project.set_dart_entrypoint_arguments(std::move(arguments));
  {
    AppWindow window(project,
                     captions ? WindowKind::kCaptions : WindowKind::kApp,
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
  if (only != nullptr) {
    ::CloseHandle(only);
  }
  ::CoUninitialize();
  return EXIT_SUCCESS;
}
