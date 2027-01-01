#ifndef RUNNER_FRAME_PACING_H_
#define RUNNER_FRAME_PACING_H_

#include <functional>
#include <thread>

void SteadyFrames();

class HeadsetClock {
 public:
  explicit HeadsetClock(std::function<bool()> wait);
  ~HeadsetClock();

 private:
  void Listen();
  std::function<bool()> wait_;
  std::thread thread_;
};

#endif  // RUNNER_FRAME_PACING_H_
