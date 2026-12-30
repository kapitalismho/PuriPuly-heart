#include "panel_surface.h"

#include <dwmapi.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>

namespace {
namespace wgc = winrt::Windows::Graphics::Capture;
namespace dx = winrt::Windows::Graphics::DirectX;
using Microsoft::WRL::ComPtr;
using winrt::check_hresult;
std::mutex upload_mutex;
PanelSurface* uploader = nullptr;
constexpr UINT kTagWidth = 56;
constexpr ULONGLONG kStallMs = 750;

template <class T>
auto FullRate(T& session, int)
    -> decltype(session.MinUpdateInterval(), void()) {
  try {
    session.MinUpdateInterval(std::chrono::milliseconds(0));
  } catch (const winrt::hresult_error&) {
    OutputDebugStringW(L"SteamVR capture uses the system update interval\n");
  }
}
template <class T>
void FullRate(T&, long) {}
}

struct PanelSurface::Capture {
  HWND host = nullptr;
  HWND view = nullptr;
  wgc::GraphicsCaptureItem item{nullptr};
  wgc::Direct3D11CaptureFramePool pool{nullptr};
  wgc::GraphicsCaptureSession session{nullptr};

  void Bind(HWND child) {
    if (!wgc::GraphicsCaptureSession::IsSupported())
      throw winrt::hresult_not_implemented();
    host = CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, L"STATIC",
                           L"PuriPuly Dashboard", WS_POPUP | WS_CLIPCHILDREN,
                           10, 10, width, height + strip, nullptr, nullptr,
                           GetModuleHandleW(nullptr), nullptr);
    if (!host) winrt::throw_last_error();
    BOOL cloak = TRUE;
    check_hresult(
        DwmSetWindowAttribute(host, DWMWA_CLOAK, &cloak, sizeof(cloak)));
    view = child;
    SetParent(view, host);
    if (GetParent(view) != host) throw winrt::hresult_error(E_FAIL);
    MoveWindow(view, 0, 0, width, height + strip, TRUE);
    ShowWindow(view, SW_SHOWNOACTIVATE);
    SetWindowPos(host, HWND_BOTTOM, 0, 0, 0, 0,
                 SWP_NOACTIVATE | SWP_NOSIZE | SWP_NOMOVE | SWP_SHOWWINDOW);
    DWORD hidden = 0;
    check_hresult(
        DwmGetWindowAttribute(host, DWMWA_CLOAKED, &hidden, sizeof(hidden)));
    if (!hidden) throw winrt::hresult_error(E_FAIL);
    auto factory = winrt::get_activation_factory<wgc::GraphicsCaptureItem,
                                                 IGraphicsCaptureItemInterop>();
    check_hresult(factory->CreateForWindow(
        host, winrt::guid_of<wgc::GraphicsCaptureItem>(),
        winrt::put_abi(item)));
  }

  void Start(ID3D11Device* device) {
    const auto size = item.Size();
    if (size.Width != width || size.Height != height + strip)
      throw winrt::hresult_invalid_argument();
    winrt::com_ptr<IDXGIDevice> adapter;
    check_hresult(device->QueryInterface(IID_PPV_ARGS(adapter.put())));
    winrt::com_ptr<IInspectable> inspect;
    check_hresult(
        CreateDirect3D11DeviceFromDXGIDevice(adapter.get(), inspect.put()));
    pool = wgc::Direct3D11CaptureFramePool::CreateFreeThreaded(
        inspect.as<dx::Direct3D11::IDirect3DDevice>(),
        dx::DirectXPixelFormat::B8G8R8A8UIntNormalized, 2, size);
    session = pool.CreateCaptureSession(item);
    session.IsCursorCaptureEnabled(false);
    FullRate(session, 0);
    session.StartCapture();
  }

  void Stop() {
    if (session) {
      session.Close();
      session = nullptr;
    }
    if (pool) {
      pool.Close();
      pool = nullptr;
    }
  }
  ~Capture() {
    try {
      Stop();
    } catch (const winrt::hresult_error&) {
      OutputDebugStringW(L"SteamVR capture already closed\n");
    }
    if (host) {
      if (view && GetParent(view) == host) {
        ShowWindow(view, SW_HIDE);
        SetParent(view, HWND_MESSAGE);
      }
      DestroyWindow(host);
    }
  }
};

PanelSurface::PanelSurface(int adapter) {
  ComPtr<IDXGIFactory> factory;
  ComPtr<IDXGIAdapter> output;
  check_hresult(CreateDXGIFactory(IID_PPV_ARGS(&factory)));
  check_hresult(factory->EnumAdapters(adapter, &output));
  check_hresult(D3D11CreateDevice(output.Get(), D3D_DRIVER_TYPE_UNKNOWN,
                                  nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                                  nullptr, 0, D3D11_SDK_VERSION, &device_,
                                  nullptr, &context_));
}
PanelSurface::~PanelSurface() { Hide(); }

void PanelSurface::Attach(HWND child) {
  capture_ = std::make_unique<Capture>();
  try {
    capture_->Bind(child);
  } catch (const winrt::hresult_error&) {
    capture_.reset();
  }
}

void PanelSurface::Allocate() {
  D3D11_TEXTURE2D_DESC d{};
  d.Width = width;
  d.Height = height;
  d.ArraySize = d.MipLevels = d.SampleDesc.Count = 1;
  d.Format =
      Capturing() ? DXGI_FORMAT_B8G8R8A8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
  d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
  check_hresult(
      device_->CreateTexture2D(&d, nullptr, texture_.ReleaseAndGetAddressOf()));
  d.Usage = D3D11_USAGE_STAGING;
  d.BindFlags = 0;
  d.CPUAccessFlags =
      Capturing() ? D3D11_CPU_ACCESS_READ : D3D11_CPU_ACCESS_WRITE;
  if (Capturing()) {
    d.Width = kTagWidth;
    d.Height = 1;
  }
  check_hresult(
      device_->CreateTexture2D(&d, nullptr, staging_.ReleaseAndGetAddressOf()));
  if (!capture_) {
    std::lock_guard guard(upload_mutex);
    uploader = this;
  }
}

void PanelSurface::Show() {
  first_ = expected_ = sent_ = 0;
  deadline_ = 0;
  if (capture_) {
    try {
      capture_->Start(device_.Get());
      Allocate();
      return;
    } catch (const winrt::hresult_error&) {
      capture_.reset();
    }
  }
  Allocate();
}

void PanelSurface::Hide() {
  std::lock_guard guard(upload_mutex);
  uploader = nullptr;
  uploaded_ = false;
  if (capture_) {
    try {
      capture_->Stop();
    } catch (const winrt::hresult_error&) {
      capture_.reset();
    }
  }
  staging_.Reset();
  texture_.Reset();
}

void PanelSurface::UseStaging() {
  capture_.reset();
  Allocate();
}

void PanelSurface::Expect(int revision) {
  if (!first_) first_ = revision;
  expected_ = revision;
  if (sent_ == expected_)
    deadline_ = 0;
  else if (!deadline_)
    deadline_ = GetTickCount64() + kStallMs;
}

ID3D11Texture2D* PanelSurface::Next() {
  if (!capture_ || expected_ == sent_) return nullptr;
  try {
    if (GetTickCount64() >= deadline_)
      throw winrt::hresult_error(HRESULT_FROM_WIN32(ERROR_TIMEOUT));
    auto frame = capture_->pool.TryGetNextFrame();
    if (!frame) return nullptr;
    const auto size = frame.ContentSize();
    if (size.Width != width || size.Height != height + strip)
      throw winrt::hresult_invalid_argument();
    auto access = frame.Surface()
                      .as<::Windows::Graphics::DirectX::Direct3D11::
                              IDirect3DDxgiInterfaceAccess>();
    winrt::com_ptr<ID3D11Texture2D> source;
    check_hresult(access->GetInterface(IID_PPV_ARGS(source.put())));
    const UINT left = (width - kTagWidth) / 2;
    D3D11_BOX marker{left, height, 0, left + kTagWidth, height + 1, 1};
    context_->CopySubresourceRegion(staging_.Get(), 0, 0, 0, 0, source.get(), 0,
                                    &marker);
    D3D11_MAPPED_SUBRESOURCE data{};
    check_hresult(context_->Map(staging_.Get(), 0, D3D11_MAP_READ, 0, &data));
    int bits = 0;
    for (int i = 0; i < 14; ++i) {
      if (static_cast<BYTE*>(data.pData)[i * 16 + 8] > 128) bits |= 1 << i;
    }
    context_->Unmap(staging_.Get(), 0);
    const int revision = bits & 4095;
    if ((bits >> 12) != 1 || !revision || revision == sent_ ||
        (revision - (sent_ ? sent_ : first_) + 4095) % 4095 > 2047)
      return nullptr;
    D3D11_BOX content{0, 0, 0, width, height, 1};
    context_->CopySubresourceRegion(texture_.Get(), 0, 0, 0, 0, source.get(), 0,
                                    &content);
    context_->Flush();
    sent_ = revision;
    deadline_ = sent_ == expected_ ? 0 : GetTickCount64() + kStallMs;
    return texture_.Get();
  } catch (const winrt::hresult_error&) {
    UseStaging();
    return nullptr;
  }
}

extern "C" __declspec(dllexport) void UploadPanel(const uint8_t* pixels) {
  std::lock_guard guard(upload_mutex);
  if (uploader) uploader->Upload(pixels);
}

void PanelSurface::Upload(const uint8_t* pixels) {
  D3D11_MAPPED_SUBRESOURCE data{};
  if (FAILED(context_->Map(staging_.Get(), 0, D3D11_MAP_WRITE, 0, &data)))
    return;
  for (int y = 0; y < height; ++y) {
    memcpy(static_cast<BYTE*>(data.pData) + data.RowPitch * y,
           pixels + width * 4 * y, width * 4);
  }
  context_->Unmap(staging_.Get(), 0);
  uploaded_ = true;
}

ID3D11Texture2D* PanelSurface::Uploaded() {
  std::lock_guard guard(upload_mutex);
  if (!uploaded_) return nullptr;
  uploaded_ = false;
  context_->CopyResource(texture_.Get(), staging_.Get());
  context_->Flush();
  return texture_.Get();
}
