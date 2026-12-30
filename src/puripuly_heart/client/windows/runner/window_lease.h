#pragma once

#include <windows.h>

#include <string>
#include <thread>

class WindowLease {
 public:
  ~WindowLease();
  bool Acquire(const std::wstring& core, const std::wstring& settings,
               const std::string& hello, const std::string& instance);
  bool Alive() const;
  void Release();

 private:
  HANDLE input_ = nullptr;
  HANDLE process_ = nullptr;
  std::thread drain_;
};
