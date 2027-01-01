#include "frame_pacing.h"

#include <windows.h>

#include <dwmapi.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>

namespace {

constexpr int64_t kSecond = 1000000000;
constexpr int64_t kLead = 10000000;
constexpr int64_t kRest = 250000000;
constexpr int64_t kSlowest = 50000000;

std::atomic<int64_t> asked{0};
std::atomic<int64_t> beat{0};
std::atomic<int64_t> beat_period{0};

int64_t Nanoseconds(uint64_t ticks, int64_t frequency) {
  const int64_t whole = static_cast<int64_t>(ticks);
  return whole / frequency * kSecond + whole % frequency * kSecond / frequency;
}

int64_t Now() {
  LARGE_INTEGER frequency;
  LARGE_INTEGER counter;
  ::QueryPerformanceFrequency(&frequency);
  ::QueryPerformanceCounter(&counter);
  return Nanoseconds(counter.QuadPart, frequency.QuadPart);
}

int64_t IntervalReaching(int64_t next, int64_t period) {
  constexpr int64_t kClose = 50000;
  constexpr int64_t kReach = 5000;
  const int64_t base = next / ((next + period / 2) / period);
  int64_t best = base;
  int64_t least = period;
  for (int64_t step = 0; step <= kReach && least > kClose; ++step) {
    for (const int64_t interval : {base - step, base + step}) {
      const int64_t late = interval - 1 - (next - 1) % interval;
      if (late < least) {
        least = late;
        best = interval;
      }
    }
  }
  return best;
}

HRESULT WINAPI AlignedTiming(HWND window, DWM_TIMING_INFO *info) {
  asked = Now();
  asked.notify_one();
  HRESULT result = S_OK;
  int64_t period = beat_period;
  int64_t vblank = beat;
  if (period == 0) {
    result = ::DwmGetCompositionTimingInfo(window, info);
    if (FAILED(result) || info->qpcRefreshPeriod == 0) {
      return result;
    }
    LARGE_INTEGER frequency;
    ::QueryPerformanceFrequency(&frequency);
    period = Nanoseconds(info->qpcRefreshPeriod, frequency.QuadPart);
    vblank = Nanoseconds(info->qpcVBlank, frequency.QuadPart);
  }
  const int64_t now = Now();
  const int64_t start = vblank - std::min(kLead, period * 9 / 10);
  int64_t wait = (start - now) % period;
  if (wait <= 0) {
    wait += period;
  }
  info->rateRefresh.uiNumerator = static_cast<UINT32>(kSecond);
  info->rateRefresh.uiDenominator =
      static_cast<UINT32>(IntervalReaching(now + wait, period));
  return result;
}

void AlignFrames(HMODULE engine) {
  auto *image = reinterpret_cast<BYTE *>(engine);
  const auto *headers = reinterpret_cast<const IMAGE_NT_HEADERS *>(
      image + reinterpret_cast<const IMAGE_DOS_HEADER *>(image)->e_lfanew);
  const DWORD table =
      headers->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT]
          .VirtualAddress;
  if (table == 0) {
    return;
  }
  for (const auto *library =
           reinterpret_cast<const IMAGE_DELAYLOAD_DESCRIPTOR *>(image + table);
       library->DllNameRVA != 0; ++library) {
    if (::lstrcmpiA(reinterpret_cast<const char *>(image + library->DllNameRVA),
                    "dwmapi.dll") != 0) {
      continue;
    }
    const auto *name = reinterpret_cast<const IMAGE_THUNK_DATA *>(
        image + library->ImportNameTableRVA);
    auto *address = reinterpret_cast<IMAGE_THUNK_DATA *>(
        image + library->ImportAddressTableRVA);
    for (; name->u1.AddressOfData != 0; ++name, ++address) {
      if (IMAGE_SNAP_BY_ORDINAL(name->u1.Ordinal) ||
          std::string_view(reinterpret_cast<const IMAGE_IMPORT_BY_NAME *>(
                               image + name->u1.AddressOfData)
                               ->Name) != "DwmGetCompositionTimingInfo") {
        continue;
      }
      DWORD access;
      if (::VirtualProtect(address, sizeof(*address), PAGE_READWRITE,
                           &access)) {
        address->u1.Function = reinterpret_cast<ULONGLONG>(&AlignedTiming);
        ::VirtualProtect(address, sizeof(*address), access, &access);
      }
      return;
    }
  }
}

void KeepTimerPrecise() {
  PROCESS_POWER_THROTTLING_STATE state{};
  state.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
  state.ControlMask = PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
  ::SetProcessInformation(::GetCurrentProcess(), ProcessPowerThrottling,
                          &state, sizeof(state));
}

}  // namespace

HeadsetClock::HeadsetClock(std::function<bool()> wait)
    : wait_(std::move(wait)), thread_([this] { Listen(); }) {}

HeadsetClock::~HeadsetClock() {
  asked = -1;
  asked.notify_one();
  thread_.join();
}

void HeadsetClock::Listen() {
  std::array<int64_t, 15> intervals{};
  size_t count = 0;
  int64_t last = 0;
  for (int64_t request = asked; request >= 0; request = asked) {
    if (Now() - request > kRest) {
      asked.wait(request);
      continue;
    }
    if (!wait_()) {
      ::Sleep(10);
      continue;
    }
    const int64_t now = Now();
    const int64_t since = now - std::exchange(last, now);
    const bool rested = since > kSlowest;
    if (!rested) {
      intervals[count++ % intervals.size()] = since;
    }
    if (count < intervals.size()) {
      continue;
    }
    auto sorted = intervals;
    const auto middle = sorted.begin() + sorted.size() / 2;
    std::nth_element(sorted.begin(), middle, sorted.end());
    int64_t sum = 0;
    int64_t agreed = 0;
    for (const int64_t interval : intervals) {
      if (std::abs(interval - *middle) <= *middle / 4) {
        sum += interval;
        ++agreed;
      }
    }
    const int64_t period = sum / agreed;
    const int64_t error = (now - beat + period / 2) % period - period / 2;
    beat = rested || beat_period == 0 ? now : now - error + error / 8;
    beat_period = period;
  }
}

void SteadyFrames() {
  KeepTimerPrecise();
  if (const HMODULE engine = ::GetModuleHandleW(L"flutter_windows.dll")) {
    AlignFrames(engine);
  }
}
