#include "window_lease.h"

#include <array>
#include <future>
#include <memory>

namespace {
using Handle = std::unique_ptr<void, decltype(&CloseHandle)>;

bool Send(HANDLE pipe, const std::string& text) {
  DWORD written = 0;
  return WriteFile(pipe, text.data(), static_cast<DWORD>(text.size()), &written,
                   nullptr) &&
         written == text.size();
}
}

WindowLease::~WindowLease() { Release(); }

bool WindowLease::Alive() const {
  return process_ && WaitForSingleObject(process_, 0) == WAIT_TIMEOUT;
}

bool WindowLease::Acquire(const std::wstring& core,
                          const std::wstring& settings,
                          const std::string& hello,
                          const std::string& instance) {
  if (process_) return false;
  SECURITY_ATTRIBUTES security{sizeof(security), nullptr, TRUE};
  HANDLE read, write;
  if (!CreatePipe(&read, &write, &security, 0)) return false;
  Handle child_in(read, CloseHandle), input(write, CloseHandle);
  if (!CreatePipe(&read, &write, &security, 0)) return false;
  Handle output(read, CloseHandle), child_out(write, CloseHandle);
  if (!SetHandleInformation(input.get(), HANDLE_FLAG_INHERIT, 0) ||
      !SetHandleInformation(output.get(), HANDLE_FLAG_INHERIT, 0))
    return false;
  STARTUPINFOEXW startup{};
  startup.StartupInfo.cb = sizeof(startup);
  startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  startup.StartupInfo.hStdInput = child_in.get();
  startup.StartupInfo.hStdOutput = child_out.get();
  startup.StartupInfo.hStdError = child_out.get();
  SIZE_T bytes = 0;
  InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
  auto storage = std::make_unique<BYTE[]>(bytes);
  startup.lpAttributeList =
      reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.get());
  if (!InitializeProcThreadAttributeList(startup.lpAttributeList, 1, 0, &bytes))
    return false;
  HANDLE inherited[] = {child_in.get(), child_out.get()};
  PROCESS_INFORMATION child{};
  auto line = L"\"" + core + L"\" --config \"" + settings +
              L"\" run-headless --attended --attach-only";
  bool started =
      UpdateProcThreadAttribute(startup.lpAttributeList, 0,
                                PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                sizeof(inherited), nullptr, nullptr) &&
      CreateProcessW(core.c_str(), line.data(), nullptr, nullptr, TRUE,
                     CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                     nullptr, &startup.StartupInfo, &child);
  DeleteProcThreadAttributeList(startup.lpAttributeList);
  if (!started) return false;
  CloseHandle(child.hThread);
  child_in.reset();
  child_out.reset();
  input_ = input.release();
  process_ = child.hProcess;
  std::promise<bool> result;
  auto connected = result.get_future();
  drain_ = std::thread([pipe = std::move(output), instance,
                        joined = std::move(result)]() mutable {
    std::array<char, 8192> buffer;
    std::string pending;
    DWORD count;
    bool accepted = false;
    while (ReadFile(pipe.get(), buffer.data(),
                    static_cast<DWORD>(buffer.size()), &count, nullptr) &&
           count) {
      if (accepted) continue;
      pending.append(buffer.data(), count);
      while (auto end = pending.find('\n') + 1) {
        const auto message = pending.substr(0, end);
        pending.erase(0, end);
        if (message.find("\"type\":\"welcome\"") != std::string::npos &&
            message.find(instance) != std::string::npos) {
          joined.set_value(true);
          accepted = true;
          break;
        }
      }
      if (pending.size() > 65536) break;
    }
    if (!accepted) joined.set_value(false);
  });
  if (Send(input_, hello + "\n") &&
      connected.wait_for(std::chrono::seconds(3)) ==
          std::future_status::ready &&
      connected.get())
    return true;
  Release();
  return false;
}

void WindowLease::Release() {
  if (!process_) return;
  if (Alive()) Send(input_, "{\"type\":\"bye\"}\n");
  CloseHandle(input_);
  if (WaitForSingleObject(process_, 1500) == WAIT_TIMEOUT)
    TerminateProcess(process_, 1);
  drain_.join();
  CloseHandle(process_);
  process_ = nullptr;
}
