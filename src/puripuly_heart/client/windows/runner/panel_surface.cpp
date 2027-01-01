#include "panel_surface.h"

#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace {
using Microsoft::WRL::ComPtr;
constexpr ULONGLONG kStallMs = 750;
std::mutex gate;
PanelSurface* live = nullptr;

void Check(HRESULT status) {
  if (FAILED(status)) throw std::runtime_error("SteamVR panel surface");
}

template <class F>
void Replace(void* object, int slot, F with, F* original) {
  if (*original) return;
  void** entry = *static_cast<void***>(object) + slot;
  DWORD access;
  if (!VirtualProtect(entry, sizeof(*entry), PAGE_READWRITE, &access)) return;
  *original = reinterpret_cast<F>(*entry);
  *entry = reinterpret_cast<void*>(with);
  VirtualProtect(entry, sizeof(*entry), access, &access);
}

using CreateFn = HRESULT(STDMETHODCALLTYPE*)(
    IDXGIFactory2*, IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*,
    const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*, IDXGISwapChain1**);
using PresentFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT);
using Present1Fn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain1*, UINT, UINT,
                                               const DXGI_PRESENT_PARAMETERS*);
constexpr int kCreateSlot = 15;
constexpr int kPresentSlot = 8;
constexpr int kPresent1Slot = 22;
CreateFn create = nullptr;
PresentFn present = nullptr;
Present1Fn present1 = nullptr;

bool Taken(IDXGISwapChain* chain) {
  std::lock_guard guard(gate);
  return live && live->Take(chain);
}

HRESULT STDMETHODCALLTYPE OnPresent(IDXGISwapChain* chain, UINT interval,
                                    UINT flags) {
  return Taken(chain) ? S_OK : present(chain, interval, flags);
}

HRESULT STDMETHODCALLTYPE OnPresent1(IDXGISwapChain1* chain, UINT interval,
                                     UINT flags,
                                     const DXGI_PRESENT_PARAMETERS* changes) {
  return Taken(chain) ? S_OK : present1(chain, interval, flags, changes);
}

HRESULT STDMETHODCALLTYPE OnCreate(IDXGIFactory2* factory, IUnknown* device,
                                   HWND window,
                                   const DXGI_SWAP_CHAIN_DESC1* shape,
                                   const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* full,
                                   IDXGIOutput* output,
                                   IDXGISwapChain1** chain) {
  const auto status =
      create(factory, device, window, shape, full, output, chain);
  if (SUCCEEDED(status)) {
    Replace(*chain, kPresentSlot, &OnPresent, &present);
    Replace(*chain, kPresent1Slot, &OnPresent1, &present1);
  }
  return status;
}
}

PanelSurface::PanelSurface(int adapter, Submit submit)
    : submit_(std::move(submit)) {
  ComPtr<IDXGIFactory2> factory;
  Check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
  Check(factory->EnumAdapters(adapter, &adapter_));
  Replace(factory.Get(), kCreateSlot, &OnCreate, &create);
  std::lock_guard guard(gate);
  live = this;
}

PanelSurface::~PanelSurface() {
  std::lock_guard guard(gate);
  live = nullptr;
}

void PanelSurface::Attach(HWND view) {
  std::lock_guard guard(gate);
  view_ = view;
}

void PanelSurface::Show() {
  std::lock_guard guard(gate);
  refused_ = false;
  shown_ = true;
}

void PanelSurface::Hide() {
  std::lock_guard guard(gate);
  shown_ = false;
  drawing_ = 0;
  staging_.Reset();
  upload_.Reset();
  texture_.Reset();
}

bool PanelSurface::Direct() const {
  const auto since = drawing_.load();
  return !refused_ && !(since && GetTickCount64() - since > kStallMs);
}

void PanelSurface::Drawing() {
  ULONGLONG none = 0;
  drawing_.compare_exchange_strong(none, GetTickCount64());
}

bool PanelSurface::Take(IDXGISwapChain* chain) {
  ComPtr<IDXGISwapChain1> source;
  ComPtr<ID3D11Texture2D> picture;
  HWND window = nullptr;
  if (FAILED(chain->QueryInterface(IID_PPV_ARGS(&source))) ||
      FAILED(source->GetHwnd(&window)) || !window || window != view_ ||
      FAILED(chain->GetBuffer(0, IID_PPV_ARGS(&picture))))
    return false;
  drawing_ = 0;
  if (shown_ && !refused_) Send(picture.Get());
  return true;
}

bool PanelSurface::Foreign(ID3D11Device* device) {
  if (device == flutter_.Get()) return foreign_;
  ComPtr<IDXGIDevice> link;
  ComPtr<IDXGIAdapter> adapter;
  DXGI_ADAPTER_DESC mine{}, headset{};
  if (FAILED(device->QueryInterface(IID_PPV_ARGS(&link))) ||
      FAILED(link->GetAdapter(&adapter)) || FAILED(adapter->GetDesc(&mine)) ||
      FAILED(adapter_->GetDesc(&headset)))
    return true;
  flutter_ = device;
  staging_.Reset();
  foreign_ = mine.AdapterLuid.LowPart != headset.AdapterLuid.LowPart ||
             mine.AdapterLuid.HighPart != headset.AdapterLuid.HighPart;
  return foreign_;
}

void PanelSurface::Send(ID3D11Texture2D* picture) {
  ComPtr<ID3D11Device> device;
  picture->GetDevice(&device);
  if (FAILED(device->GetDeviceRemovedReason())) {
    broken_ = true;
    return;
  }
  if (!Foreign(device.Get())) {
    refused_ = !submit_(picture);
    return;
  }
  ComPtr<ID3D11DeviceContext> context;
  device->GetImmediateContext(&context);
  D3D11_TEXTURE2D_DESC shape;
  picture->GetDesc(&shape);
  if (!staging_) {
    auto copy = shape;
    copy.Usage = D3D11_USAGE_STAGING;
    copy.BindFlags = copy.MiscFlags = 0;
    copy.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(device->CreateTexture2D(&copy, nullptr, &staging_))) {
      refused_ = true;
      return;
    }
  }
  context->CopyResource(staging_.Get(), picture);
  D3D11_MAPPED_SUBRESOURCE data{};
  if (FAILED(context->Map(staging_.Get(), 0, D3D11_MAP_READ, 0, &data))) {
    refused_ = true;
    return;
  }
  Upload(data.pData, data.RowPitch, shape.Format);
  context->Unmap(staging_.Get(), 0);
}

void PanelSurface::Upload(const void* pixels, UINT pitch, DXGI_FORMAT format) {
  if (!shown_) return;
  if (!device_ &&
      FAILED(D3D11CreateDevice(adapter_.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                               D3D11_CREATE_DEVICE_BGRA_SUPPORT, nullptr, 0,
                               D3D11_SDK_VERSION, &device_, nullptr,
                               &context_))) {
    broken_ = true;
    return;
  }
  D3D11_TEXTURE2D_DESC shape{};
  if (texture_) texture_->GetDesc(&shape);
  if (shape.Format != format) {
    shape = {};
    shape.Width = width;
    shape.Height = height;
    shape.ArraySize = shape.MipLevels = shape.SampleDesc.Count = 1;
    shape.Format = format;
    shape.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    auto source = shape;
    source.Usage = D3D11_USAGE_STAGING;
    source.BindFlags = 0;
    source.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(device_->CreateTexture2D(&shape, nullptr,
                                        texture_.ReleaseAndGetAddressOf())) ||
        FAILED(device_->CreateTexture2D(&source, nullptr,
                                        upload_.ReleaseAndGetAddressOf()))) {
      broken_ = true;
      return;
    }
  }
  D3D11_MAPPED_SUBRESOURCE data{};
  if (FAILED(context_->Map(upload_.Get(), 0, D3D11_MAP_WRITE, 0, &data))) {
    broken_ = true;
    return;
  }
  for (int row = 0; row < height; ++row) {
    std::memcpy(static_cast<BYTE*>(data.pData) + data.RowPitch * row,
                static_cast<const BYTE*>(pixels) + pitch * row, width * 4);
  }
  context_->Unmap(upload_.Get(), 0);
  context_->CopyResource(texture_.Get(), upload_.Get());
  if (!submit_(texture_.Get())) broken_ = true;
}

extern "C" __declspec(dllexport) void PanelDrawing() {
  if (live) live->Drawing();
}

extern "C" __declspec(dllexport) void PanelUpload(const uint8_t* pixels) {
  std::lock_guard guard(gate);
  if (live)
    live->Upload(pixels, PanelSurface::width * 4, DXGI_FORMAT_R8G8B8A8_UNORM);
}
