#include "dashboard.h"

#include <bcrypt.h>
#include <openvr.h>
#include <tlhelp32.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <memory>

#include "panel.h"
#include "utils.h"

namespace {
using namespace vr;
namespace fs = std::filesystem;
constexpr char kApp[] = "com.salee.puripulyheart";
fs::path Executable() {
  wchar_t path[32768];
  const auto size = GetModuleFileNameW(nullptr, path, 32768);
  return fs::path(std::wstring(path, size));
}

bool Trusted(const fs::path& path) {
  constexpr char pin[] =
      "bab8ac6ef64e68a9ca53315b0014d131088584b2efdfa6db511d67ec03cfcb4a";
  std::ifstream file(path, std::ios::binary);
  if (!file) return false;
  BCRYPT_HASH_HANDLE hash;
  if (!BCRYPT_SUCCESS(BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &hash, nullptr,
                                       0, nullptr, 0, 0)))
    return false;
  std::array<UCHAR, 16384> buffer;
  while (file) {
    file.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
    if (!BCRYPT_SUCCESS(BCryptHashData(hash, buffer.data(),
                                       static_cast<ULONG>(file.gcount()), 0)))
      break;
  }
  UCHAR digest[32];
  const bool ok = file.eof() && BCRYPT_SUCCESS(BCryptFinishHash(
                                    hash, digest, sizeof(digest), 0));
  BCryptDestroyHash(hash);
  if (!ok) return false;
  constexpr char hex[] = "0123456789abcdef";
  for (size_t i = 0; i < sizeof(digest); ++i) {
    if (pin[2 * i] != hex[digest[i] >> 4] ||
        pin[2 * i + 1] != hex[digest[i] & 15])
      return false;
  }
  return true;
}

class Runtime {
 public:
  Runtime() {
    const auto path = Executable().parent_path() / L"openvr_api.dll";
    if (!Trusted(path)) return;
    dll_ = LoadLibraryExW(
        path.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (dll_) {
      init_ = Load<decltype(init_)>("VR_InitInternal2");
      get_ = Load<decltype(get_)>("VR_GetGenericInterface");
      shutdown_ = Load<decltype(shutdown_)>("VR_ShutdownInternal");
    }
  }
  ~Runtime() {
    Stop();
    if (dll_) FreeLibrary(dll_);
  }
  bool Start(EVRApplicationType role) {
    if (!init_ || !shutdown_ || !get_) return false;
    EVRInitError err = VRInitError_None;
    init_(&err, role, nullptr);
    active_ = err == VRInitError_None;
    return active_;
  }
  void Stop() {
    if (active_) shutdown_();
    active_ = false;
  }
  template <class T>
  T* Get(const char* version) {
    EVRInitError err = VRInitError_None;
    auto p = get_(version, &err);
    return err == VRInitError_None ? static_cast<T*>(p) : nullptr;
  }

 private:
  template <class T>
  T Load(const char* symbol) {
    auto address = GetProcAddress(dll_, symbol);
    T function;
    static_assert(sizeof(function) == sizeof(address));
    memcpy(&function, &address, sizeof(function));
    return function;
  }
  HMODULE dll_ = nullptr;
  bool active_ = false;
  decltype(&VR_InitInternal2) init_ = nullptr;
  decltype(&VR_ShutdownInternal) shutdown_ = nullptr;
  decltype(&VR_GetGenericInterface) get_ = nullptr;
};

DWORD SteamServer() {
  HANDLE list = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
  if (list == INVALID_HANDLE_VALUE) return 0;
  PROCESSENTRY32W entry{sizeof(entry)};
  DWORD found = 0;
  for (auto more = Process32FirstW(list, &entry); more;
       more = Process32NextW(list, &entry)) {
    if (!_wcsicmp(entry.szExeFile, L"vrserver.exe")) {
      found = entry.th32ProcessID;
      break;
    }
  }
  CloseHandle(list);
  return found;
}
}

int SteamStartup(const std::string& action) {
  wchar_t local[32768];
  const auto size = GetEnvironmentVariableW(L"LOCALAPPDATA", local, 32768);
  if (!size || size >= 32768) return 2;
  const auto choice =
      fs::path(local) / L"puripuly-heart" / L"settings.json.steamvr";
  const auto path = Executable().parent_path() / L"PuriPulyHeart.vrmanifest";
  const auto manifest = Utf8FromUtf16(path.c_str());
  std::string previous;
  {
    std::ifstream saved(choice, std::ios::binary);
    std::getline(saved, previous);
  }
  const bool opted = !previous.empty();
  const bool same =
      opted && !_wcsicmp(Utf16FromUtf8(previous).c_str(), path.c_str());
  if (action == "steamvr-status") return same ? 0 : 1;
  if (action == "register-steamvr" && !opted) return 0;
  if (action == "unregister-steamvr" && !same) return 0;
  const bool enable =
      action == "enable-steamvr" || action == "register-steamvr";
  std::error_code error;
  if (!enable && opted) {
    fs::remove(choice, error);
    if (error) return 2;
  }
  Runtime runtime;
  if (!runtime.Start(VRApplication_Utility)) return 2;
  auto apps = runtime.Get<IVRApplications>(IVRApplications_Version);
  if (!apps) return 2;
  if (!enable) {
    if (apps->IsApplicationInstalled(kApp))
      apps->SetApplicationAutoLaunch(kApp, false);
    auto result = apps->RemoveApplicationManifest(manifest.c_str());
    return result == VRApplicationError_None ||
                   result == VRApplicationError_NoManifest
               ? 0
               : 2;
  }
  if (opted && !same &&
      fs::path(Utf16FromUtf8(previous)).filename() == path.filename()) {
    apps->RemoveApplicationManifest(previous.c_str());
  }
  const auto added = apps->AddApplicationManifest(manifest.c_str());
  if (added != VRApplicationError_None &&
      !(same && added == VRApplicationError_AppKeyAlreadyExists))
    return 2;
  if (apps->SetApplicationAutoLaunch(kApp, true) != VRApplicationError_None ||
      !apps->GetApplicationAutoLaunch(kApp)) {
    if (!same) apps->RemoveApplicationManifest(manifest.c_str());
    return 2;
  }
  if (same) return 0;
  fs::create_directories(choice.parent_path(), error);
  const auto temp =
      choice.wstring() + L"." + std::to_wstring(GetCurrentProcessId());
  std::ofstream file(fs::path(temp), std::ios::binary);
  file << manifest;
  file.close();
  if (file &&
      MoveFileExW(temp.c_str(), choice.c_str(), MOVEFILE_REPLACE_EXISTING))
    return 0;
  DeleteFileW(temp.c_str());
  apps->SetApplicationAutoLaunch(kApp, false);
  apps->RemoveApplicationManifest(manifest.c_str());
  return 2;
}

HANDLE LaunchDashboard(const std::vector<std::string>& arguments) {
  const auto server = SteamServer();
  if (!server) return nullptr;
  auto exe = Executable();
  auto line = L"\"" + exe.wstring() + L"\" run-dashboard " +
              std::to_wstring(GetCurrentProcessId()) + L" " +
              std::to_wstring(server);
  for (size_t i = 0; i < arguments.size(); ++i) {
    if (arguments[i] == "--config" && i + 1 < arguments.size()) {
      line += L" --config \"" + Utf16FromUtf8(arguments[i + 1]) + L"\"";
      break;
    }
    if (arguments[i].rfind("--config=", 0) == 0) {
      line += L" \"" + Utf16FromUtf8(arguments[i]) + L"\"";
      break;
    }
  }
  STARTUPINFOW startup{sizeof(startup)};
  PROCESS_INFORMATION child{};
  if (!CreateProcessW(exe.c_str(), line.data(), nullptr, nullptr, FALSE,
                      CREATE_NO_WINDOW, nullptr, nullptr, &startup, &child))
    return nullptr;
  CloseHandle(child.hThread);
  return child.hProcess;
}

int RunDashboard(const std::vector<std::string>& arguments) {
  if (arguments.size() < 3) return EXIT_FAILURE;
  const auto owner = OpenProcess(SYNCHRONIZE, FALSE,
                                 strtoul(arguments[1].c_str(), nullptr, 10));
  if (!owner) return EXIT_FAILURE;
  const auto server = OpenProcess(SYNCHRONIZE, FALSE,
                                  strtoul(arguments[2].c_str(), nullptr, 10));
  if (!server) {
    CloseHandle(owner);
    return EXIT_FAILURE;
  }
  int code = EXIT_FAILURE;
  Runtime runtime;
  if (runtime.Start(VRApplication_Background)) {
    auto system = runtime.Get<IVRSystem>(IVRSystem_Version);
    auto overlay = runtime.Get<IVROverlay>(IVROverlay_Version);
    if (system && overlay &&
        system->SetSDKVersion(k_nSteamVRVersionMajor, k_nSteamVRVersionMinor,
                              k_nSteamVRVersionBuild) == VRInitError_None) {
      code = RunPanel(*system, *overlay, owner, server, arguments);
    }
  }
  CloseHandle(server);
  CloseHandle(owner);
  return code;
}
