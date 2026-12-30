#include "app_window.h"

#include <commctrl.h>
#include <dwmapi.h>
#include <flutter/standard_method_codec.h>
#include <flutter_windows.h>
#include <shellapi.h>
#include <tlhelp32.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <utility>

#include "dashboard.h"
#include "folder_dialog.h"
#include "resource.h"
#include "utils.h"

#ifndef DWMWA_WINDOW_CORNER_PREFERENCE
#define DWMWA_WINDOW_CORNER_PREFERENCE 33
#endif

namespace {

constexpr const wchar_t kClassName[] = L"PuriPulyHeartWindow";
constexpr UINT kCheckOrder = WM_APP + 1;
constexpr UINT kLeave = WM_APP + 2;
constexpr UINT_PTR kForceExitTimer = 1;
constexpr UINT_PTR kCoveredTimer = 2;
constexpr UINT_PTR kSupervisor = 3;
constexpr UINT kPark = WM_APP + 3;
constexpr ULONGLONG kKeepHidden = 10 * 60 * 1000;
constexpr UINT kCoverMs = 1000;
constexpr UINT kUncoverMs = 100;
constexpr UINT kForceExitMs = 30000;
constexpr UINT_PTR kTouchpadTimer = 1;
constexpr UINT kTouchpadMs = 14;
constexpr DWORD_PTR kTouchpadRestMs = 3000;
constexpr double kScreenWidth = 2560;
constexpr double kScreenHeight = 1440;
constexpr double kSmallest = 0.75;

AppWindow *g_order_watcher = nullptr;

bool PutOnClipboard(UINT format, const void *data, size_t size) {
  const HGLOBAL memory = ::GlobalAlloc(GMEM_MOVEABLE, size);
  if (memory == nullptr) {
    return false;
  }
  std::memcpy(::GlobalLock(memory), data, size);
  ::GlobalUnlock(memory);
  if (::SetClipboardData(format, memory) == nullptr) {
    ::GlobalFree(memory);
    return false;
  }
  return true;
}

bool CopySecret(HWND window, const std::wstring &text) {
  if (!::OpenClipboard(window)) {
    return false;
  }
  constexpr DWORD kNo = 0;
  bool copied = ::EmptyClipboard() != FALSE;
  for (const auto *mark : {L"ExcludeClipboardContentFromMonitorProcessing",
                           L"CanIncludeInClipboardHistory",
                           L"CanUploadToCloudClipboard"}) {
    copied = copied && PutOnClipboard(::RegisterClipboardFormatW(mark), &kNo,
                                      sizeof(kNo));
  }
  copied = copied && PutOnClipboard(CF_UNICODETEXT, text.c_str(),
                                    (text.size() + 1) * sizeof(wchar_t));
  ::CloseClipboard();
  return copied;
}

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

LRESULT CALLBACK TrackTouchpad(HWND view, UINT message, WPARAM wparam,
                               LPARAM lparam, UINT_PTR id, DWORD_PTR used) {
  if (message == DM_POINTERHITTEST) {
    ::SetWindowSubclass(view, TrackTouchpad, id, ::GetTickCount64());
    ::SetTimer(view, kTouchpadTimer, kTouchpadMs, nullptr);
  } else if (message == WM_TIMER && wparam == kTouchpadTimer) {
    POINT cursor;
    if (::GetCursorPos(&cursor) && ::WindowFromPoint(cursor) == view) {
      ::SetWindowSubclass(view, TrackTouchpad, id, ::GetTickCount64());
    } else if (::GetTickCount64() - used > kTouchpadRestMs) {
      ::KillTimer(view, kTouchpadTimer);
    }
  } else if (message == WM_NCDESTROY) {
    ::RemoveWindowSubclass(view, TrackTouchpad, id);
  }
  return ::DefSubclassProc(view, message, wparam, lparam);
}

bool Cloaked(HWND window) {
  DWORD cloaked = 0;
  return SUCCEEDED(::DwmGetWindowAttribute(window, DWMWA_CLOAKED, &cloaked,
                                           sizeof(cloaked))) &&
         cloaked != 0;
}

bool Pictured(HWND window) {
  constexpr LONG_PTR picture =
      WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT;
  return (::GetWindowLongPtrW(window, GWL_EXSTYLE) & picture) == picture;
}

bool Overlaps(HWND window, const RECT &area) {
  RECT other;
  RECT shared;
  return ::IsWindowVisible(window) && !::IsIconic(window) &&
         ::GetWindowRect(window, &other) &&
         ::IntersectRect(&shared, &area, &other) && !Cloaked(window);
}

bool PlayingVr() {
  const HANDLE processes = ::CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
  if (processes == INVALID_HANDLE_VALUE) {
    return false;
  }
  PROCESSENTRY32W process = {};
  process.dwSize = sizeof(process);
  bool found = false;
  for (BOOL more = ::Process32FirstW(processes, &process); more && !found;
       more = ::Process32NextW(processes, &process)) {
    found = ::_wcsicmp(process.szExeFile, L"VRChat.exe") == 0 ||
            ::_wcsicmp(process.szExeFile, L"vrserver.exe") == 0;
  }
  ::CloseHandle(processes);
  return found;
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
                                    double height, HMONITOR current,
                                    double *scale) {
  struct Search {
    double x, y, width, height;
    HMONITOR current;
    int fit = 0;
    double scale = 0;
  } search{x, y, width, height, current};
  ::EnumDisplayMonitors(
      nullptr, nullptr,
      [](HMONITOR monitor, HDC, RECT *area, LPARAM data) -> BOOL {
        auto *wanted = reinterpret_cast<Search *>(data);
        const double factor = MonitorScale(monitor);
        const double left = wanted->x * factor;
        const double top = wanted->y * factor;
        const double right = left + wanted->width * factor;
        const double bottom = top + wanted->height * factor;
        const POINT center = {static_cast<LONG>((left + right) / 2),
                              static_cast<LONG>((top + bottom) / 2)};
        if (!::PtInRect(area, center)) {
          return TRUE;
        }
        const bool whole = left >= area->left && top >= area->top &&
                           right <= area->right && bottom <= area->bottom;
        const int fit = monitor == wanted->current ? 3 : whole ? 2 : 1;
        if (fit > wanted->fit) {
          wanted->fit = fit;
          wanted->scale = factor;
        }
        return TRUE;
      },
      reinterpret_cast<LPARAM>(&search));
  if (search.fit == 0) {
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
  if (dashboard_) ::CloseHandle(dashboard_);
  Retire();
  WatchOrder(false);
  if (window_ != nullptr) {
    ::DestroyWindow(window_);
  }
}

SIZE AppWindow::Fitting(HMONITOR monitor, RECT *work) const {
  MONITORINFO info{};
  info.cbSize = sizeof(info);
  ::GetMonitorInfoW(monitor, &info);
  *work = info.rcWork;
  const RECT &screen = info.rcMonitor;
  const double share = std::min((screen.right - screen.left) / kScreenWidth,
                                (screen.bottom - screen.top) / kScreenHeight);
  const double scale =
      std::min({std::max(share, MonitorScale(monitor) * kSmallest),
                static_cast<double>(work->right - work->left) / kWidth,
                static_cast<double>(work->bottom - work->top) / kHeight});
  return SIZE{static_cast<LONG>(std::lround(kWidth * scale)),
              static_cast<LONG>(std::lround(kHeight * scale))};
}

RECT AppWindow::Placement() const {
  POINT cursor{};
  ::GetCursorPos(&cursor);
  RECT work;
  const SIZE size =
      Fitting(::MonitorFromPoint(cursor, MONITOR_DEFAULTTOPRIMARY), &work);
  const LONG left = work.left + (work.right - work.left - size.cx) / 2;
  const LONG top = work.top + (work.bottom - work.top - size.cy) / 2;
  return RECT{left, top, left + size.cx, top + size.cy};
}

void AppWindow::Refit(const RECT &wanted) {
  RECT work;
  const SIZE size =
      Fitting(::MonitorFromRect(&wanted, MONITOR_DEFAULTTONEAREST), &work);
  POINT cursor{};
  ::GetCursorPos(&cursor);
  LONG left = wanted.left;
  LONG top = wanted.top;
  if (dragging_ && ::PtInRect(&wanted, cursor)) {
    left = cursor.x - ::MulDiv(cursor.x - wanted.left, size.cx,
                               wanted.right - wanted.left);
    top = cursor.y - ::MulDiv(cursor.y - wanted.top, size.cy,
                              wanted.bottom - wanted.top);
  } else {
    left = std::clamp(left, work.left, work.right - size.cx);
    top = std::clamp(top, work.top, work.bottom - size.cy);
  }
  const bool settling = std::exchange(settling_, true);
  ::SetWindowPos(window_, nullptr, left, top, size.cx, size.cy,
                 SWP_NOZORDER | SWP_NOACTIVATE);
  settling_ = settling;
}

void AppWindow::MatchMonitor() {
  if (kind_ != WindowKind::kApp || settling_ || ::IsIconic(window_)) {
    return;
  }
  RECT area;
  ::GetWindowRect(window_, &area);
  RECT work;
  const SIZE size =
      Fitting(::MonitorFromRect(&area, MONITOR_DEFAULTTONEAREST), &work);
  if (size.cx != area.right - area.left || size.cy != area.bottom - area.top) {
    Refit(area);
  }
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
  return OpenView(true);
}

bool AppWindow::OpenView(bool first) {
  const bool captions = kind_ == WindowKind::kCaptions;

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
  if (::SetWindowSubclass(view_, TrackTouchpad, 0, 0)) {
    ::KillTimer(view_, kTouchpadTimer);
  }
  if (!captions) {
    if (first) {
      ::SetFocus(view_);
      controller_->engine()->SetNextFrameCallback([this]() {
        ::ShowWindow(window_, SW_SHOWNORMAL);
        Activate();
      });
    } else if (::GetForegroundWindow() == window_) {
      ::SetFocus(view_);
    }
    controller_->ForceRedraw();
    ::SetTimer(window_, kCoveredTimer, kCoverMs, nullptr);
  }
  return true;
}

void AppWindow::Supervise() {
  if (closing_ || !supervising_) return;
  const auto now = ::GetTickCount64();
  if (parked_ && !lease_.Alive()) {
    ::PostMessageW(window_, kLeave, 0, 0);
    return;
  }
  if (dashboard_ && ::WaitForSingleObject(dashboard_, 0) == WAIT_OBJECT_0) {
    ::CloseHandle(dashboard_);
    dashboard_ = nullptr;
  }
  if (!dashboard_ && now >= retry_after_) {
    dashboard_ = LaunchDashboard(GetCommandLineArguments());
    retry_after_ = now + (dashboard_ ? 5000 : 2000);
  }
  if (!::IsIconic(window_) && ::IsWindowVisible(window_)) {
    hidden_since_ = 0;
    if (parked_) {
      parked_ = false;
      if (!OpenView(false)) ::PostMessageW(window_, kLeave, 0, 0);
    }
  } else if (!parked_) {
    if (!hidden_since_) hidden_since_ = now;
    if (now >= hidden_since_ + kKeepHidden) {
      Tell("idle");
      hidden_since_ = now - kKeepHidden + 15000;
    }
  }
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
    case kPark:
      if (lease_.Alive() && !closing_ && !parked_ &&
          (::IsIconic(window_) || !::IsWindowVisible(window_))) {
        parked_ = true;
        ::KillTimer(window_, kCoveredTimer);
        covered_ = false;
        view_ = nullptr;
        channel_.reset();
        controller_.reset();
      } else {
        lease_.Release();
      }
      return 0;
    case WM_CLOSE:
      if (parked_) {
        ::DestroyWindow(window_);
        return 0;
      }
      Tell("close");
      if (!closing_) {
        closing_ = true;
        ::SetTimer(window_, kForceExitTimer, kForceExitMs, nullptr);
      }
      return 0;
    case kLeave:
      ::DestroyWindow(window_);
      return 0;
    case WM_TIMER:
      if (wparam == kForceExitTimer) {
        ::TerminateProcess(::GetCurrentProcess(), 1);
      }
      if (wparam == kSupervisor) Supervise();
      if (wparam == kCoveredTimer) {
        CheckCovered();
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
      if (kind_ == WindowKind::kApp) {
        Refit(*area);
        return 0;
      }
      ::SetWindowPos(window_, nullptr, area->left, area->top,
                     area->right - area->left, area->bottom - area->top,
                     SWP_NOZORDER | SWP_NOACTIVATE);
      return 0;
    }
    case WM_DISPLAYCHANGE:
      if (kind_ == WindowKind::kApp && !::IsIconic(window_)) {
        RECT area;
        ::GetWindowRect(window_, &area);
        Refit(area);
      }
      break;
    case WM_SIZE:
      if (wparam != SIZE_MINIMIZED) {
        hidden_since_ = 0;
        if (parked_) Supervise();
      }
      if (view_ != nullptr) {
        ::MoveWindow(view_, 0, 0, LOWORD(lparam), HIWORD(lparam), TRUE);
      }
      return 0;
    case WM_MOVE:
      if (!dragging_) {
        MatchMonitor();
      }
      return 0;
    case WM_ENTERSIZEMOVE:
      dragging_ = true;
      return 0;
    case WM_EXITSIZEMOVE:
      MatchMonitor();
      dragging_ = false;
      if (!::IsIconic(window_)) {
        Tell("moved");
      }
      return 0;
    case WM_ACTIVATE:
      if (view_ != nullptr && LOWORD(wparam) != WA_INACTIVE) {
        ::SetFocus(view_);
        CheckCovered();
      }
      return 0;
    case WM_ERASEBKGND:
      return 1;
    case WM_FONTCHANGE:
      if (controller_) controller_->engine()->ReloadSystemFonts();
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

HWND AppWindow::Neighbor() const {
  HWND above = HWND_TOPMOST;
  RECT mine;
  if (!::GetWindowRect(window_, &mine)) {
    return above;
  }
  for (HWND other = ::GetTopWindow(nullptr); other != nullptr;
       other = ::GetWindow(other, GW_HWNDNEXT)) {
    if (other == window_ || !Overlaps(other, mine)) {
      continue;
    }
    if (!Pictured(other)) {
      break;
    }
    above = other;
  }
  return above;
}

bool AppWindow::Raise() {
  return ::SetWindowPos(window_, Neighbor(), 0, 0, 0, 0,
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
    if ((::GetWindowLongPtrW(other, GWL_EXSTYLE) & WS_EX_TOPMOST) != 0 &&
        !Pictured(other) && Overlaps(other, mine)) {
      ahead.push_back(other);
    }
  }
  return ahead;
}

bool AppWindow::Covered() const {
  if (Cloaked(window_)) {
    return true;
  }
  struct Search {
    HWND own;
    HRGN seen;
    bool covered = false;
  };
  RECT area;
  ::GetWindowRect(window_, &area);
  Search search{window_, ::CreateRectRgnIndirect(&area)};
  ::EnumWindows(
      [](HWND other, LPARAM data) -> BOOL {
        auto *search = reinterpret_cast<Search *>(data);
        if (other == search->own) {
          return FALSE;
        }
        constexpr LONG_PTR see_through = WS_EX_LAYERED | WS_EX_TRANSPARENT;
        RECT area;
        if (!::IsWindowVisible(other) || ::IsIconic(other) ||
            (::GetWindowLongPtrW(other, GWL_EXSTYLE) & see_through) != 0 ||
            ::GetWindowRgnBox(other, &area) != ERROR || Cloaked(other) ||
            FAILED(::DwmGetWindowAttribute(other, DWMWA_EXTENDED_FRAME_BOUNDS,
                                           &area, sizeof(area)))) {
          return TRUE;
        }
        const HRGN hidden = ::CreateRectRgnIndirect(&area);
        search->covered = ::CombineRgn(search->seen, search->seen, hidden,
                                       RGN_DIFF) == NULLREGION;
        ::DeleteObject(hidden);
        return !search->covered;
      },
      reinterpret_cast<LPARAM>(&search));
  ::DeleteObject(search.seen);
  return search.covered;
}

void AppWindow::CheckCovered() {
  if (kind_ != WindowKind::kApp || channel_ == nullptr ||
      ::IsIconic(window_) || !::IsWindowVisible(window_)) {
    return;
  }
  const bool covered = Covered();
  if (covered != covered_) {
    covered_ = covered;
    ::SetTimer(window_, kCoveredTimer, covered ? kUncoverMs : kCoverMs,
               nullptr);
    channel_->InvokeMethod("covered", std::make_unique<Value>(covered));
  }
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
  const HMONITOR current =
      ::IsWindowVisible(window_)
          ? ::MonitorFromWindow(window_, MONITOR_DEFAULTTONEAREST)
          : nullptr;
  const auto found = MonitorHolding(x, y, width, height, current, &scale);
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
  if (name == "ready" && kind_ == WindowKind::kApp) {
    lease_.Release();
    supervising_ = true;
    ::SetTimer(window_, kSupervisor, 1000, nullptr);
    Supervise();
  } else if (name == "park" && values && !closing_ && !parked_ &&
             (::IsIconic(window_) || !::IsWindowVisible(window_))) {
    const auto field = [values](const char* key) {
      return std::get<std::string>(values->at(Value(key)));
    };
    if (lease_.Acquire(Utf16FromUtf8(field("core")), Utf16FromUtf8(field("config")),
                       field("hello"), field("instance"))) {
      ::PostMessageW(window_, kPark, 0, 0);
    }
  } else if (name == "minimize") {
    ::ShowWindow(window_, SW_MINIMIZE);
  } else if (name == "retire") {
    Retire();
  } else if (name == "show") {
    ::ShowWindow(window_, SW_SHOWNOACTIVATE);
    if (kind_ == WindowKind::kCaptions) {
      Raise();
    }
  } else if (name == "title" && text != nullptr) {
    ::SetWindowTextW(window_, Utf16FromUtf8(*text).c_str());
  } else if (name == "destroy") {
    ::PostMessageW(window_, kLeave, 0, 0);
  } else if (name == "open" && text != nullptr) {
    const auto opened = reinterpret_cast<INT_PTR>(
        ::ShellExecuteW(window_, L"open", Utf16FromUtf8(*text).c_str(),
                        nullptr, nullptr, SW_SHOWNORMAL));
    result->Success(Value(opened > 32));
    return;
  } else if (name == "openFolder" && text != nullptr) {
    ::ShellExecuteW(window_, L"explore", Utf16FromUtf8(*text).c_str(), nullptr,
                    nullptr, SW_SHOWNORMAL);
  } else if (name == "pickFolder") {
    const auto folder =
        PickFolder(window_, text == nullptr ? L"" : Utf16FromUtf8(*text));
    result->Success(folder ? Value(Utf8FromUtf16(folder->c_str())) : Value());
    return;
  } else if (name == "copySecret" && text != nullptr) {
    if (!CopySecret(window_, Utf16FromUtf8(*text))) {
      result->Error("clipboard", "The clipboard did not take the text");
      return;
    }
  } else if (name == "playing") {
    result->Success(Value(PlayingVr()));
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
