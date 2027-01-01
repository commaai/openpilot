#include <algorithm>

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

void test_merge_events() {
  using Which = cereal::Event::Which;
  SegmentManager::EventData data;
  // Use eidx_segnum to distinguish events with identical timestamps and message types.
  auto check = [&](const std::vector<Event> &events, const std::vector<int> &expected) {
    data.appendEvents(events);
    REQUIRE(std::is_sorted(data.events.begin(), data.events.end()));
    std::vector<int> ids;
    for (const auto &event : data.events) ids.push_back(event.eidx_segnum);
    REQUIRE(ids == expected);
  };

  check({}, {});
  check({{Which::INIT_DATA, 0, {}}}, {});
  check({{Which::CAN, 1, {}, 1}, {Which::CAR_STATE, 3, {}, 2}}, {1, 2});
  check({{Which::INIT_DATA, 0, {}}}, {1, 2});
  check({{Which::INIT_DATA, 0, {}}, {Which::CAR_STATE, 3, {}, 3}, {Which::CAN, 5, {}, 4}}, {1, 2, 3, 4});
  check({{Which::CAN, 3, {}, 5}, {Which::CAR_STATE, 3, {}, 6}, {Which::CAN, 5, {}, 7}}, {1, 5, 2, 3, 6, 4, 7});
  check({{Which::CAN, 0, {}, 8}}, {8, 1, 5, 2, 3, 6, 4, 7});
}

int main() {
  return run_native_test([]() {
    test_route_ranges();
    test_merge_events();
  });
}
