#ifndef RUNNER_APP_WINDOW_H_
#define RUNNER_APP_WINDOW_H_

#include <flutter/dart_project.h>
#include <flutter/encodable_value.h>
#include <flutter/flutter_view_controller.h>
#include <flutter/method_channel.h>
#include <windows.h>

#include <memory>
#include <vector>

#include "window_lease.h"

enum class WindowKind { kApp, kCaptions };

class AppWindow {
 public:
  AppWindow(const flutter::DartProject &project, WindowKind kind,
            HANDLE claim, UINT activate_message);
  ~AppWindow();

  AppWindow(const AppWindow &) = delete;
  AppWindow &operator=(const AppWindow &) = delete;

  bool Create();

  static constexpr const wchar_t *kTitle = L"PuriPuly <3";
  static constexpr int kWidth = 1136;
  static constexpr int kHeight = 850;

 private:
  using Value = flutter::EncodableValue;

  static LRESULT CALLBACK WndProc(HWND window, UINT message, WPARAM wparam,
                                  LPARAM lparam) noexcept;
  static void CALLBACK OrderChanged(HWINEVENTHOOK hook, DWORD event,
                                    HWND window, LONG object, LONG child,
                                    DWORD thread, DWORD time);
  LRESULT Handle(UINT message, WPARAM wparam, LPARAM lparam) noexcept;
  void HandleCall(const flutter::MethodCall<Value> &call,
                  std::unique_ptr<flutter::MethodResult<Value>> result);
  void Tell(const char *event);
  SIZE Fitting(HMONITOR monitor, RECT *work) const;
  RECT Placement() const;
  void Refit(const RECT &wanted);
  void MatchMonitor();
  bool OpenView(bool first);
  void Supervise();
  WindowLease lease_;
  HANDLE dashboard_ = nullptr;
  ULONGLONG hidden_since_ = 0;
  ULONGLONG retry_after_ = 0;
  bool supervising_ = false;
  bool parked_ = false;
  void Activate();
  void Retire();
  void SetClickThrough(bool enabled);
  bool Raise();
  HWND Neighbor() const;
  void WatchOrder(bool enabled);
  void CheckOrder();
  std::vector<HWND> TopmostAhead() const;
  bool Covered() const;
  void CheckCovered();
  Value Bounds() const;
  void SetBounds(double x, double y, double width, double height);

  flutter::DartProject project_;
  const WindowKind kind_;
  HANDLE claim_;
  UINT activate_message_;
  HWND window_ = nullptr;
  HWND view_ = nullptr;
  std::unique_ptr<flutter::FlutterViewController> controller_;
  std::unique_ptr<flutter::MethodChannel<Value>> channel_;
  std::vector<HWINEVENTHOOK> hooks_;
  std::vector<HWND> ahead_;
  bool closing_ = false;
  bool dragging_ = false;
  bool settling_ = false;
  bool covered_ = false;
  bool order_pending_ = false;
  bool others_moved_ = false;
};

#endif  // RUNNER_APP_WINDOW_H_
