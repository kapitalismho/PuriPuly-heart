#include "app_window.h"

#include <dwmapi.h>
#include <flutter/standard_method_codec.h>
#include <flutter_windows.h>
#include <shellapi.h>

#include <cmath>
#include <optional>
#include <string>

#include "folder_dialog.h"
#include "resource.h"
#include "utils.h"

#ifndef DWMWA_WINDOW_CORNER_PREFERENCE
#define DWMWA_WINDOW_CORNER_PREFERENCE 33
#endif

namespace {

constexpr const wchar_t kClassName[] = L"PuriPulyHeartWindow";
constexpr UINT kCheckOrder = WM_APP + 1;
constexpr UINT_PTR kForceExitTimer = 1;
constexpr UINT kForceExitMs = 15000;

AppWindow *g_order_watcher = nullptr;

void MakeTransparent(HWND window) {
  struct AccentPolicy {
    int state;
    int flags;
    int color;
    int animation;
  };
  struct CompositionAttribute {
    int attribute;
    void *data;
    ULONG size;
  };
  using SetAttribute = BOOL(WINAPI *)(HWND, CompositionAttribute *);
  const auto set_attribute = reinterpret_cast<SetAttribute>(::GetProcAddress(
      ::GetModuleHandleW(L"user32.dll"), "SetWindowCompositionAttribute"));
  if (set_attribute != nullptr) {
    AccentPolicy policy = {2, 2, 0, 0};
    CompositionAttribute data = {19, &policy, sizeof(policy)};
    set_attribute(window, &data);
  }
  const DWORD square = 1;
  ::DwmSetWindowAttribute(window, DWMWA_WINDOW_CORNER_PREFERENCE, &square,
                          sizeof(square));
}

double MonitorScale(HMONITOR monitor) {
  return FlutterDesktopGetDpiForMonitor(monitor) / 96.0;
}

double Number(const flutter::EncodableMap &values, const char *name) {
  const auto found = values.find(flutter::EncodableValue(name));
  if (found == values.end()) {
    return 0;
  }
  if (const auto *real = std::get_if<double>(&found->second)) {
    return *real;
  }
  return static_cast<double>(found->second.LongValue());
}

std::optional<POINT> MonitorHolding(double x, double y, double width,
                                    double height, double *scale) {
  struct Search {
    double x, y, width, height;
    double scale = 0;
  } search{x, y, width, height};
  ::EnumDisplayMonitors(
      nullptr, nullptr,
      [](HMONITOR monitor, HDC, RECT *area, LPARAM data) -> BOOL {
        auto *wanted = reinterpret_cast<Search *>(data);
        const double factor = MonitorScale(monitor);
        const POINT center = {
            static_cast<LONG>((wanted->x + wanted->width / 2) * factor),
            static_cast<LONG>((wanted->y + wanted->height / 2) * factor)};
        if (!::PtInRect(area, center)) {
          return TRUE;
        }
        wanted->scale = factor;
        return FALSE;
      },
      reinterpret_cast<LPARAM>(&search));
  if (search.scale == 0) {
    return std::nullopt;
  }
  *scale = search.scale;
  return POINT{static_cast<LONG>(std::lround(x * search.scale)),
               static_cast<LONG>(std::lround(y * search.scale))};
}

}  // namespace

AppWindow::AppWindow(const flutter::DartProject &project, WindowKind kind,
                     HANDLE claim, UINT activate_message)
    : project_(project),
      kind_(kind),
      claim_(claim),
      activate_message_(activate_message) {}

AppWindow::~AppWindow() {
  Retire();
  WatchOrder(false);
  if (window_ != nullptr) {
    ::DestroyWindow(window_);
  }
}

RECT AppWindow::Placement() const {
  POINT cursor{};
  ::GetCursorPos(&cursor);
  const HMONITOR monitor =
      ::MonitorFromPoint(cursor, MONITOR_DEFAULTTOPRIMARY);
  MONITORINFO info{};
  info.cbSize = sizeof(info);
  ::GetMonitorInfoW(monitor, &info);
  const RECT work = info.rcWork;
  double scale = MonitorScale(monitor);
  scale = std::min({scale, static_cast<double>(work.right - work.left) / kWidth,
                    static_cast<double>(work.bottom - work.top) / kHeight});
  const LONG width = static_cast<LONG>(std::lround(kWidth * scale));
  const LONG height = static_cast<LONG>(std::lround(kHeight * scale));
  const LONG left = work.left + (work.right - work.left - width) / 2;
  const LONG top = work.top + (work.bottom - work.top - height) / 2;
  return RECT{left, top, left + width, top + height};
}

bool AppWindow::Create() {
  const HINSTANCE instance = ::GetModuleHandleW(nullptr);
  WNDCLASSW window_class{};
  window_class.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
  window_class.lpszClassName = kClassName;
  window_class.hInstance = instance;
  window_class.hIcon = ::LoadIconW(instance, MAKEINTRESOURCEW(IDI_APP_ICON));
  window_class.lpfnWndProc = AppWindow::WndProc;
  ::RegisterClassW(&window_class);

  const RECT place = Placement();
  const bool captions = kind_ == WindowKind::kCaptions;
  const DWORD style = WS_POPUP | WS_MINIMIZEBOX | WS_SYSMENU;
  window_ = ::CreateWindowExW(
      captions ? WS_EX_TOPMOST | WS_EX_APPWINDOW : WS_EX_APPWINDOW, kClassName,
      kTitle, style, place.left, place.top, place.right - place.left,
      place.bottom - place.top, nullptr, nullptr, instance, this);
  if (window_ == nullptr) {
    return false;
  }
  MakeTransparent(window_);

  RECT area;
  ::GetClientRect(window_, &area);
  controller_ = std::make_unique<flutter::FlutterViewController>(
      area.right, area.bottom, project_);
  if (controller_->engine() == nullptr || controller_->view() == nullptr) {
    return false;
  }
  channel_ = std::make_unique<flutter::MethodChannel<Value>>(
      controller_->engine()->messenger(), "puripuly/window",
      &flutter::StandardMethodCodec::GetInstance());
  channel_->SetMethodCallHandler([this](const auto &call, auto result) {
    HandleCall(call, std::move(result));
  });
  view_ = controller_->view()->GetNativeWindow();
  ::SetParent(view_, window_);
  ::MoveWindow(view_, 0, 0, area.right, area.bottom, TRUE);
  if (!captions) {
    ::SetFocus(view_);
    controller_->engine()->SetNextFrameCallback([this]() {
      ::ShowWindow(window_, SW_SHOWNORMAL);
      Activate();
    });
    controller_->ForceRedraw();
  }
  return true;
}

LRESULT CALLBACK AppWindow::WndProc(HWND window, UINT message, WPARAM wparam,
                                    LPARAM lparam) noexcept {
  if (message == WM_NCCREATE) {
    const auto *create = reinterpret_cast<CREATESTRUCTW *>(lparam);
    auto *self = static_cast<AppWindow *>(create->lpCreateParams);
    self->window_ = window;
    ::SetWindowLongPtrW(window, GWLP_USERDATA,
                        reinterpret_cast<LONG_PTR>(self));
  } else if (auto *self = reinterpret_cast<AppWindow *>(
                 ::GetWindowLongPtrW(window, GWLP_USERDATA))) {
    return self->Handle(message, wparam, lparam);
  }
  return ::DefWindowProcW(window, message, wparam, lparam);
}

LRESULT AppWindow::Handle(UINT message, WPARAM wparam,
                          LPARAM lparam) noexcept {
  if (message == activate_message_ && activate_message_ != 0) {
    Activate();
    return 0;
  }
  if (controller_ != nullptr) {
    const std::optional<LRESULT> handled =
        controller_->HandleTopLevelWindowProc(window_, message, wparam, lparam);
    if (handled) {
      return *handled;
    }
  }
  switch (message) {
    case WM_CLOSE:
      Tell("close");
      ::SetTimer(window_, kForceExitTimer, kForceExitMs, nullptr);
      return 0;
    case WM_TIMER:
      if (wparam == kForceExitTimer) {
        ::TerminateProcess(::GetCurrentProcess(), 1);
      }
      return 0;
    case WM_DESTROY:
      WatchOrder(false);
      channel_ = nullptr;
      controller_ = nullptr;
      window_ = nullptr;
      ::PostQuitMessage(0);
      return 0;
    case WM_DPICHANGED: {
      const auto *area = reinterpret_cast<RECT *>(lparam);
      ::SetWindowPos(window_, nullptr, area->left, area->top,
                     area->right - area->left, area->bottom - area->top,
                     SWP_NOZORDER | SWP_NOACTIVATE);
      return 0;
    }
    case WM_SIZE:
      if (view_ != nullptr && wparam != SIZE_MINIMIZED) {
        ::MoveWindow(view_, 0, 0, LOWORD(lparam), HIWORD(lparam), TRUE);
      }
      return 0;
    case WM_WINDOWPOSCHANGED:
      if ((reinterpret_cast<WINDOWPOS *>(lparam)->flags & SWP_NOMOVE) == 0) {
        Tell("moved");
      }
      break;
    case WM_ACTIVATE:
      if (view_ != nullptr && LOWORD(wparam) != WA_INACTIVE) {
        ::SetFocus(view_);
      }
      return 0;
    case WM_ERASEBKGND:
      return 1;
    case WM_FONTCHANGE:
      controller_->engine()->ReloadSystemFonts();
      break;
    case kCheckOrder:
      CheckOrder();
      return 0;
  }
  return ::DefWindowProcW(window_, message, wparam, lparam);
}

void AppWindow::Tell(const char *event) {
  if (channel_ != nullptr) {
    channel_->InvokeMethod(event, nullptr);
  }
}

void AppWindow::Activate() {
  if (::IsIconic(window_)) {
    ::ShowWindow(window_, SW_RESTORE);
  } else {
    ::ShowWindow(window_, SW_SHOW);
  }
  ::SetForegroundWindow(window_);
}

void AppWindow::Retire() {
  activate_message_ = 0;
  if (window_ != nullptr) {
    ::ShowWindow(window_, SW_HIDE);
  }
  if (claim_ != nullptr) {
    ::CloseHandle(claim_);
    claim_ = nullptr;
  }
}

void AppWindow::SetClickThrough(bool enabled) {
  constexpr LONG_PTR through = WS_EX_TRANSPARENT | WS_EX_LAYERED;
  const LONG_PTR style = ::GetWindowLongPtrW(window_, GWL_EXSTYLE);
  ::SetWindowLongPtrW(window_, GWL_EXSTYLE,
                      enabled ? style | through : style & ~through);
}

bool AppWindow::Raise() {
  return ::SetWindowPos(window_, HWND_TOPMOST, 0, 0, 0, 0,
                        SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE |
                            SWP_ASYNCWINDOWPOS) != 0;
}

void CALLBACK AppWindow::OrderChanged(HWINEVENTHOOK, DWORD, HWND window, LONG,
                                      LONG, DWORD, DWORD) {
  AppWindow *self = g_order_watcher;
  if (self == nullptr) {
    return;
  }
  self->others_moved_ = self->others_moved_ || window != self->window_;
  if (!self->order_pending_) {
    self->order_pending_ = ::PostMessageW(self->window_, kCheckOrder, 0, 0) != 0;
  }
}

void AppWindow::WatchOrder(bool enabled) {
  for (const HWINEVENTHOOK hook : hooks_) {
    ::UnhookWinEvent(hook);
  }
  hooks_.clear();
  order_pending_ = false;
  others_moved_ = false;
  g_order_watcher = enabled ? this : nullptr;
  if (!enabled) {
    return;
  }
  ahead_ = TopmostAhead();
  for (const DWORD event :
       {EVENT_SYSTEM_FOREGROUND, EVENT_OBJECT_SHOW, EVENT_OBJECT_REORDER}) {
    const HWINEVENTHOOK hook = ::SetWinEventHook(
        event, event, nullptr, OrderChanged, 0, 0, WINEVENT_OUTOFCONTEXT);
    if (hook != nullptr) {
      hooks_.push_back(hook);
    }
  }
}

std::vector<HWND> AppWindow::TopmostAhead() const {
  std::vector<HWND> ahead;
  RECT mine;
  if (!::GetWindowRect(window_, &mine)) {
    return ahead;
  }
  for (HWND other = ::GetWindow(window_, GW_HWNDPREV);
       other != nullptr && ahead.size() < 256;
       other = ::GetWindow(other, GW_HWNDPREV)) {
    RECT area;
    RECT shared;
    if (::IsWindowVisible(other) && !::IsIconic(other) &&
        (::GetWindowLongPtrW(other, GWL_EXSTYLE) & WS_EX_TOPMOST) != 0 &&
        ::GetWindowRect(other, &area) &&
        ::IntersectRect(&shared, &mine, &area)) {
      ahead.push_back(other);
    }
  }
  return ahead;
}

void AppWindow::CheckOrder() {
  order_pending_ = false;
  const bool others = others_moved_;
  others_moved_ = false;
  if (hooks_.empty() || !::IsWindowVisible(window_)) {
    return;
  }
  auto ahead = TopmostAhead();
  if (ahead == ahead_) {
    return;
  }
  ahead_ = std::move(ahead);
  if (!ahead_.empty() && others) {
    Raise();
  }
}

flutter::EncodableValue AppWindow::Bounds() const {
  RECT area{};
  ::GetWindowRect(window_, &area);
  const double scale = FlutterDesktopGetDpiForHWND(window_) / 96.0;
  return Value(flutter::EncodableMap{
      {Value("x"), Value(area.left / scale)},
      {Value("y"), Value(area.top / scale)},
      {Value("width"), Value((area.right - area.left) / scale)},
      {Value("height"), Value((area.bottom - area.top) / scale)},
      {Value("visible"), Value(::IsWindowVisible(window_) != 0)},
      {Value("handle"), Value(static_cast<int64_t>(
                            reinterpret_cast<intptr_t>(window_)))},
      {Value("process"), Value(static_cast<int64_t>(::GetCurrentProcessId()))},
  });
}

void AppWindow::SetBounds(double x, double y, double width, double height) {
  double scale = FlutterDesktopGetDpiForHWND(window_) / 96.0;
  const auto found = MonitorHolding(x, y, width, height, &scale);
  const POINT origin =
      found.value_or(POINT{static_cast<LONG>(std::lround(x * scale)),
                           static_cast<LONG>(std::lround(y * scale))});
  const int pixel_width = static_cast<int>(std::lround(width * scale));
  const int pixel_height = static_cast<int>(std::lround(height * scale));
  for (int pass = 0; pass < 2; ++pass) {
    ::SetWindowPos(window_, nullptr, origin.x, origin.y, pixel_width,
                   pixel_height, SWP_NOZORDER | SWP_NOACTIVATE);
  }
}

void AppWindow::HandleCall(
    const flutter::MethodCall<Value> &call,
    std::unique_ptr<flutter::MethodResult<Value>> result) {
  const std::string &name = call.method_name();
  const auto *values =
      std::get_if<flutter::EncodableMap>(call.arguments());
  const auto *text = std::get_if<std::string>(call.arguments());
  const auto *flag = std::get_if<bool>(call.arguments());
  if (name == "drag") {
    result->Success();
    ::ReleaseCapture();
    ::SendMessageW(window_, WM_SYSCOMMAND, SC_MOVE | HTCAPTION, 0);
    return;
  }
  if (name == "minimize") {
    ::ShowWindow(window_, SW_MINIMIZE);
  } else if (name == "retire") {
    Retire();
  } else if (name == "show") {
    ::ShowWindow(window_, SW_SHOWNOACTIVATE);
  } else if (name == "activate") {
    Activate();
  } else if (name == "title" && text != nullptr) {
    ::SetWindowTextW(window_, Utf16FromUtf8(*text).c_str());
  } else if (name == "destroy") {
    result->Success();
    ::DestroyWindow(window_);
    return;
  } else if (name == "open" && text != nullptr) {
    const auto opened = reinterpret_cast<INT_PTR>(
        ::ShellExecuteW(window_, L"open", Utf16FromUtf8(*text).c_str(),
                        nullptr, nullptr, SW_SHOWNORMAL));
    result->Success(Value(opened > 32));
    return;
  } else if (name == "pickFolder") {
    const auto folder =
        PickFolder(window_, text == nullptr ? L"" : Utf16FromUtf8(*text));
    result->Success(folder ? Value(Utf8FromUtf16(folder->c_str())) : Value());
    return;
  } else if (name == "bounds") {
    result->Success(Bounds());
    return;
  } else if (name == "setBounds" && values != nullptr) {
    SetBounds(Number(*values, "x"), Number(*values, "y"),
              Number(*values, "width"), Number(*values, "height"));
    result->Success(Bounds());
    return;
  } else if (name == "clickThrough" && flag != nullptr) {
    SetClickThrough(*flag);
    const bool raised = Raise();
    WatchOrder(*flag);
    result->Success(Value(raised));
    return;
  } else {
    result->NotImplemented();
    return;
  }
  result->Success();
}
