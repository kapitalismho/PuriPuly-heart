#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {
using PythonMain = int (*)(int, wchar_t **);

std::filesystem::path ExecutablePath() {
  std::wstring filename(32768, L'\0');
  const DWORD count = ::GetModuleFileNameW(nullptr, filename.data(),
                                           static_cast<DWORD>(filename.size()));
  if (count == 0 || count == filename.size()) {
    return {};
  }
  filename.resize(count);
  return std::filesystem::path(filename);
}

bool SetEnvironment(const wchar_t *name, const std::wstring &value) {
  return ::_wputenv_s(name, value.c_str()) == 0;
}

bool ConfigureEnvironment(const std::filesystem::path &root) {
  const auto app = root / L"app";
  const auto python_archive = app / L"python.zip";
  const auto stdlib_archive = root / L"python314.zip";
  const auto dependencies = root / L"site-packages";
  const auto dlls = root / L"DLLs";
  const auto python = root / L"python.exe";
  const auto core = root / L"PuriPulyHeartCore.exe";
  std::error_code error;
  if (!std::filesystem::is_regular_file(python, error) ||
      !std::filesystem::is_regular_file(core, error) ||
      !std::filesystem::is_regular_file(python_archive, error) ||
      !std::filesystem::is_regular_file(stdlib_archive, error) ||
      !std::filesystem::is_directory(dependencies, error) ||
      !std::filesystem::is_directory(dlls, error)) {
    return false;
  }
  wchar_t system_directory[MAX_PATH] = {};
  if (::GetSystemDirectoryW(system_directory, MAX_PATH) == 0) {
    return false;
  }
  return SetEnvironment(L"PYTHONHOME", root.wstring()) &&
         SetEnvironment(L"PYTHONPATH", python_archive.wstring() + L";" +
                                           stdlib_archive.wstring() + L";" +
                                           app.wstring() + L";" +
                                           dependencies.wstring()) &&
         SetEnvironment(L"PATH", root.wstring() + L";" + dlls.wstring() +
                                     L";" + dependencies.wstring() + L";" +
                                     system_directory) &&
         SetEnvironment(L"PYTHONNOUSERSITE", L"1") &&
         SetEnvironment(L"PYTHONSAFEPATH", L"1") &&
         SetEnvironment(L"PYTHONDONTWRITEBYTECODE", L"1") &&
         SetEnvironment(L"PYTHONOPTIMIZE", L"0") &&
         SetEnvironment(L"PYTHONIOENCODING", L"utf-8") &&
         SetEnvironment(L"PYTHONINSPECT", L"") &&
         SetEnvironment(L"PURIPULY_HEART_NATIVE_RESOURCE_ROOT", app.wstring()) &&
         SetEnvironment(L"PURIPULY_HEART_NATIVE_RUNTIME_ROOT", root.wstring()) &&
         SetEnvironment(L"PURIPULY_HEART_NATIVE_HOST_EXECUTABLE", core.wstring()) &&
         SetEnvironment(L"PURIPULY_HEART_NATIVE_PYTHON_EXECUTABLE", python.wstring());
}

int Fail(const wchar_t *message) {
  ::fwprintf(stderr, L"PuriPuly <3: %ls (%lu)\n", message, ::GetLastError());
  return EXIT_FAILURE;
}

int RunPython(int count, wchar_t **values) {
  const auto executable = ExecutablePath();
  if (executable.empty() || !ConfigureEnvironment(executable.parent_path())) {
    return Fail(L"installed runtime layout is incomplete");
  }
  const auto library = executable.parent_path() / L"python314.dll";
  const HMODULE python = ::LoadLibraryExW(
      library.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (python == nullptr) {
    return Fail(L"cannot load the Python runtime");
  }
  const auto python_main =
      reinterpret_cast<PythonMain>(::GetProcAddress(python, "Py_Main"));
  if (python_main == nullptr) {
    return Fail(L"the Python runtime has no entry point");
  }
  std::vector<std::wstring> arguments{executable.wstring(), L"-m",
                                      L"product_bootstrap"};
#ifdef PURIPULY_CLI
  arguments.emplace_back(L"cli");
#endif
  arguments.insert(arguments.end(), values + 1, values + count);
  std::vector<wchar_t *> pointers;
  pointers.reserve(arguments.size() + 1);
  for (auto &argument : arguments) {
    pointers.push_back(argument.data());
  }
  pointers.push_back(nullptr);
  return python_main(static_cast<int>(arguments.size()), pointers.data());
}
}

#ifdef PURIPULY_CLI
int wmain(int count, wchar_t **values) { return RunPython(count, values); }
#else
int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
  return RunPython(__argc, __wargv);
}
#endif
