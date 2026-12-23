#ifndef RUNNER_FOLDER_DIALOG_H_
#define RUNNER_FOLDER_DIALOG_H_

#include <windows.h>

#include <optional>
#include <string>

std::optional<std::wstring> PickFolder(HWND owner, const std::wstring &title);

#endif  // RUNNER_FOLDER_DIALOG_H_
