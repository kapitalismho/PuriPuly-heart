#pragma once

#include <d3d11.h>
#include <windows.h>
#include <wrl/client.h>

#include <memory>
#include <mutex>

class PanelSurface {
 public:
  static constexpr int width = 1136;
  static constexpr int height = 850;
  static constexpr int strip = 2;
  explicit PanelSurface(int adapter);
  ~PanelSurface();
  void Attach(HWND child);
  void Show();
  void Hide();
  void UseStaging();
  bool Capturing() const { return capture_ != nullptr; }
  void Expect(int revision);
  ID3D11Texture2D* Next();
  void Upload(const uint8_t* pixels);
  ID3D11Texture2D* Uploaded();

 private:
  struct Capture;
  void Allocate();
  Microsoft::WRL::ComPtr<ID3D11Device> device_;
  Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
  Microsoft::WRL::ComPtr<ID3D11Texture2D> texture_, staging_;
  std::unique_ptr<Capture> capture_;
  bool uploaded_ = false;
  int first_ = 0;
  int expected_ = 0;
  int sent_ = 0;
  ULONGLONG deadline_ = 0;
};
