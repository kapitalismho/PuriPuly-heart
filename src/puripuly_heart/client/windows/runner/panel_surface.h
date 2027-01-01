#pragma once

#include <d3d11.h>
#include <dxgi1_2.h>
#include <windows.h>
#include <wrl/client.h>

#include <atomic>
#include <functional>

class PanelSurface {
 public:
  static constexpr int width = 1136;
  static constexpr int height = 850;
  using Submit = std::function<bool(ID3D11Texture2D*)>;
  PanelSurface(int adapter, Submit submit);
  ~PanelSurface();
  void Attach(HWND view);
  void Show();
  void Hide();
  bool Direct() const;
  bool Broken() const { return broken_; }
  void Drawing();
  bool Take(IDXGISwapChain* chain);
  void Upload(const void* pixels, UINT pitch, DXGI_FORMAT format);

 private:
  bool Foreign(ID3D11Device* device);
  void Send(ID3D11Texture2D* picture);
  Submit submit_;
  Microsoft::WRL::ComPtr<IDXGIAdapter> adapter_;
  Microsoft::WRL::ComPtr<ID3D11Device> device_, flutter_;
  Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
  Microsoft::WRL::ComPtr<ID3D11Texture2D> texture_, upload_, staging_;
  HWND view_ = nullptr;
  bool shown_ = false;
  bool foreign_ = false;
  std::atomic<bool> refused_ = false;
  std::atomic<bool> broken_ = false;
  std::atomic<ULONGLONG> drawing_ = 0;
};
