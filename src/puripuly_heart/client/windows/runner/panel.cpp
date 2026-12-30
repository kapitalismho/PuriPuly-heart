#include "panel.h"

#include <flutter/dart_project.h>
#include <flutter/flutter_view_controller.h>
#include <flutter/method_channel.h>
#include <flutter/standard_method_codec.h>
#include <shellapi.h>

#include <algorithm>
#include <memory>
#include <stdexcept>

#include "panel_surface.h"
#include "resource.h"
#include "utils.h"

namespace {
using namespace vr;
using Value = flutter::EncodableValue;
using Channel = flutter::MethodChannel<Value>;
using Surface = PanelSurface;
constexpr char kKey[] = "com.salee.puripulyheart";

void Check(EVROverlayError status) {
  if (status != VROverlayError_None)
    throw std::runtime_error("SteamVR dashboard unavailable");
}

void Icon(IVROverlay& api, VROverlayHandle_t handle) {
  constexpr int side = 64;
  BITMAPINFO bitmap{};
  bitmap.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bitmap.bmiHeader.biWidth = side;
  bitmap.bmiHeader.biHeight = -side;
  bitmap.bmiHeader.biPlanes = 1;
  bitmap.bmiHeader.biBitCount = 32;
  void* data = nullptr;
  auto dc = CreateCompatibleDC(nullptr);
  auto image = CreateDIBSection(dc, &bitmap, DIB_RGB_COLORS, &data, nullptr, 0);
  if (!image) {
    DeleteDC(dc);
    throw std::runtime_error("Dashboard icon");
  }
  auto old = SelectObject(dc, image);
  auto icon =
      LoadIconW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(IDI_APP_ICON));
  DrawIconEx(dc, 0, 0, icon, side, side, 0, nullptr, DI_NORMAL);
  GdiFlush();
  auto rgba = static_cast<BYTE*>(data);
  for (int i = 0; i < side * side; ++i) std::swap(rgba[i * 4], rgba[i * 4 + 2]);
  auto status = api.SetOverlayRaw(handle, data, side, side, 4);
  SelectObject(dc, old);
  DeleteObject(image);
  DeleteDC(dc);
  Check(status);
}

class Panel {
 public:
  Panel(IVRSystem& system, IVROverlay& api,
        const std::vector<std::string>& arguments)
      : system_(system), api_(api), arguments_(arguments) {}
  ~Panel() {
    Dispose();
    if (handle_) api_.DestroyOverlay(handle_);
    if (thumb_) api_.DestroyOverlay(thumb_);
  }
  void Run(HANDLE owner, HANDLE server) {
    HANDLE lifetime[] = {owner, server};
    Check(
        api_.CreateDashboardOverlay(kKey, "PuriPuly Heart", &handle_, &thumb_));
    Check(api_.SetOverlayWidthInMeters(handle_, 2.1f));
    Check(api_.SetOverlayInputMethod(handle_, VROverlayInputMethod_Mouse));
    Check(api_.SetOverlayFlag(handle_,
                              VROverlayFlags_SendVRDiscreteScrollEvents, true));
    HmdVector2_t scale{{Surface::width, Surface::height}};
    Check(api_.SetOverlayMouseScale(handle_, &scale));
    Icon(api_, thumb_);
    while (!quit_) {
      const auto wake = MsgWaitForMultipleObjectsEx(
          2, lifetime, visible_ ? 3 : 80, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
      if (wake != WAIT_OBJECT_0 + 2 && wake != WAIT_TIMEOUT) return;
      MSG msg;
      while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
        if (msg.message == WM_QUIT) return;
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
      }
      VREvent_t event{};
      while (system_.PollNextEvent(&event, sizeof(event))) {
        if (event.eventType == VREvent_Quit) {
          system_.AcknowledgeQuit_Exiting();
          return;
        }
      }
      const bool shown =
          api_.IsDashboardVisible() && (api_.IsOverlayVisible(handle_) ||
                                        api_.IsActiveDashboardOverlay(handle_));
      if (shown != visible_) Visibility(shown);
      if (retire_ && !visible_) Dispose();
      retire_ = false;
      while (api_.PollNextOverlayEvent(handle_, &event, sizeof(event)))
        if (visible_ && ready_) Pointer(event);
      if (visible_ && ready_ && !surface_->Capturing()) {
        if (auto texture = surface_->Uploaded()) Submit(texture);
      } else if (visible_ && ready_) {
        auto texture = surface_->Next();
        if (!surface_->Capturing())
          Tell("fallback");
        else if (texture)
          Submit(texture);
      }
    }
  }

 private:
  void Tell(const char* event) {
    if (ready_) channel_->InvokeMethod(event, nullptr);
  }
  void Dispose() {
    ready_ = false;
    channel_.reset();
    controller_.reset();
    surface_.reset();
  }
  void Visibility(bool shown) {
    visible_ = shown;
    previous_x_ = previous_y_ = -1;
    if (!shown) {
      Tell("hide");
      api_.ClearOverlayTexture(handle_);
      surface_->Hide();
      return;
    }
    if (!controller_) {
      int adapter = 0;
      system_.GetDXGIOutputInfo(&adapter);
      surface_ = std::make_unique<Surface>(adapter);
      flutter::DartProject project(L"data");
      project.set_dart_entrypoint_arguments(arguments_);
      controller_ = std::make_unique<flutter::FlutterViewController>(
          Surface::width, Surface::height + Surface::strip, project);
      if (!controller_->engine() || !controller_->view())
        throw std::runtime_error("Dashboard engine");
      surface_->Attach(controller_->view()->GetNativeWindow());
      channel_ = std::make_unique<Channel>(
          controller_->engine()->messenger(), "puripuly/window",
          &flutter::StandardMethodCodec::GetInstance());
      channel_->SetMethodCallHandler([this](const auto& call, auto result) {
        Handle(call, std::move(result));
      });
    }
    surface_->Show();
    if (!surface_->Capturing()) Tell("fallback");
    Tell("show");
    controller_->ForceRedraw();
  }
  void Submit(ID3D11Texture2D* texture) {
    Texture_t descriptor{texture, TextureType_DirectX, ColorSpace_Gamma};
    auto status = api_.SetOverlayTexture(handle_, &descriptor);
    if (status == VROverlayError_InvalidTexture && surface_->Capturing()) {
      surface_->UseStaging();
      Tell("fallback");
    } else if (status != VROverlayError_None)
      quit_ = true;
  }
  void Handle(const flutter::MethodCall<Value>& call,
              std::unique_ptr<flutter::MethodResult<Value>> result) {
    const auto& name = call.method_name();
    if (name == "ready") {
      ready_ = true;
      if (!surface_->Capturing()) Tell("fallback");
      Tell(visible_ ? "show" : "hide");
    } else if (name == "revision") {
      if (visible_) surface_->Expect(std::get<int>(*call.arguments()));
    } else if (name == "park") {
      retire_ = !visible_;
    } else if (name == "destroy") {
      quit_ = true;
    } else if (name == "open") {
      const auto address =
          Utf16FromUtf8(std::get<std::string>(*call.arguments()));
      result->Success(Value(reinterpret_cast<INT_PTR>(ShellExecuteW(
                                nullptr, L"open", address.c_str(), nullptr,
                                nullptr, SW_SHOWNORMAL)) > 32));
      return;
    } else if (name != "retire" && name != "drag") {
      result->NotImplemented();
      return;
    }
    result->Success();
  }
  void Pointer(const VREvent_t& event) {
    const auto type = event.eventType;
    if (type == VREvent_FocusLeave) {
      previous_x_ = previous_y_ = -1;
      Tell("exit");
      return;
    }
    const char* action;
    double x, y;
    if (type == VREvent_ScrollDiscrete) {
      action = "scroll";
      x = event.data.scroll.xdelta;
      y = event.data.scroll.ydelta;
    } else {
      const auto& mouse = event.data.mouse;
      if (type == VREvent_MouseMove) {
        if (previous_x_ == mouse.x && previous_y_ == mouse.y) return;
        action = "move";
      } else if ((type == VREvent_MouseButtonDown ||
                  type == VREvent_MouseButtonUp) &&
                 mouse.button == VRMouseButton_Left) {
        action = type == VREvent_MouseButtonDown ? "down" : "up";
      } else
        return;
      x = previous_x_ = mouse.x;
      y = Surface::height - (previous_y_ = mouse.y);
    }
    channel_->InvokeMethod(action,
                           std::make_unique<Value>(std::vector<double>{x, y}));
  }
  IVRSystem& system_;
  IVROverlay& api_;
  const std::vector<std::string>& arguments_;
  VROverlayHandle_t handle_ = 0, thumb_ = 0;
  std::unique_ptr<Surface> surface_;
  std::unique_ptr<flutter::FlutterViewController> controller_;
  std::unique_ptr<Channel> channel_;
  bool visible_ = false, ready_ = false, retire_ = false, quit_ = false;
  float previous_x_ = -1, previous_y_ = -1;
};
}

int RunPanel(vr::IVRSystem& system, vr::IVROverlay& overlays, HANDLE owner,
             HANDLE server, const std::vector<std::string>& arguments) {
  try {
    Panel(system, overlays, arguments).Run(owner, server);
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    OutputDebugStringA(error.what());
    return EXIT_FAILURE;
  }
}
