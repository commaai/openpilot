#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <thread>

#include <kj/common.h>

#include "common/tests/native_test.h"
#include "tools/replay/replay.h"
#include "tools/replay/route.h"

void test_route_ranges() {
  struct Range {
    const char *suffix;
    int begin;
    int end;
  };
  const Range ranges[] = {
    {"", 0, -1},
    {"/:15", 0, 15},
    {"/:0", 0, 0},
    {"/0:15", 0, 15},
    {"/5:15", 5, 15},
    {"/5:", 5, -1},
    {"/5", 5, 5},
    {"--5", 5, -1},
  };
  for (const std::string route : {DEMO_ROUTE, "64e16c4237493597/00000033--332a5f9d82"}) {
    const auto full = Route::parseRoute(route);
    REQUIRE(!full.str.empty());
    for (const auto &range : ranges) {
      const auto parsed = Route::parseRoute(route + range.suffix);
      REQUIRE(parsed.str == full.str);
      REQUIRE(parsed.dongle_id == full.dongle_id);
      REQUIRE(parsed.timestamp == full.timestamp);
      REQUIRE(parsed.begin_segment == range.begin);
      REQUIRE(parsed.end_segment == range.end);
    }
  }
}

void test_interrupt_during_playback() {
  using namespace std::chrono_literals;
  namespace fs = std::filesystem;
  auto dir = (fs::temp_directory_path() / "replay-XXXXXX").string();
  REQUIRE(mkdtemp(dir.data()) != nullptr);
  KJ_DEFER(fs::remove_all(dir));
  const auto segment = fs::path(dir) / (Route::parseRoute(DEMO_ROUTE).timestamp + "--0");
  fs::create_directory(segment);

  // Leave time to interrupt the wait for the two events with identical keys.
  const std::vector<uint64_t> times = {1'000'000'000, 1'500'000'000, 1'500'000'000, 1'510'000'000};
  std::ofstream log(segment / "rlog", std::ios::binary);
  for (auto time : times) {
    MessageBuilder msg;
    auto event = msg.initEvent();
    event.setLogMonoTime(time);
    event.initCan(0);
    auto bytes = msg.toBytes();
    log.write(reinterpret_cast<const char *>(bytes.begin()), bytes.size());
  }
  log.close();
  REQUIRE(log.good());

  std::promise<void> started, finished;
  std::vector<uint64_t> received;
  Replay replay(DEMO_ROUTE, {"can"}, {}, nullptr, REPLAY_FLAG_NO_VIPC | REPLAY_FLAG_NO_LOOP, dir);
  replay.installEventFilter([&](const Event *event) {
    received.push_back(event->mono_time);
    if (event->mono_time == times.front()) started.set_value();
    if (event->mono_time == times.back()) finished.set_value();
    return true;
  });
  REQUIRE(replay.load());
  replay.start();
  REQUIRE(started.get_future().wait_for(5s) == std::future_status::ready);
  std::this_thread::sleep_for(20ms);
  replay.pause(true);
  replay.setSpeed(8.0);
  replay.pause(false);
  REQUIRE(finished.get_future().wait_for(5s) == std::future_status::ready);
  replay.stop();
  REQUIRE(received == times);
}

int main() {
  return run_native_test([]() {
    test_route_ranges();
    test_interrupt_during_playback();
  });
}
