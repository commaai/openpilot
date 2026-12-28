#include <cstdlib>
#include <filesystem>
#include <fstream>

#include "common/tests/native_test.h"
#include "tools/replay/download_cache.h"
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

// A caller-supplied cache belongs to the caller. The private replay cache
// should disappear only after all readers have finished with it.
void test_download_cache() {
  const bool existing = getenv("COMMA_CACHE") != nullptr;
  const std::string previous = existing ? getenv("COMMA_CACHE") : "";
  unsetenv("COMMA_CACHE");

  const auto root = std::filesystem::temp_directory_path();
  std::filesystem::path path;
  {
    ReplayDownloadCache session;
    REQUIRE(session.init(root.string()));
    REQUIRE(getenv("COMMA_CACHE") != nullptr);
    path = getenv("COMMA_CACHE");
    REQUIRE(std::filesystem::equivalent(path.parent_path(), root));
    REQUIRE(std::filesystem::is_directory(path));
    std::ofstream(path / "segment") << "data";
    {
      ReplayDownloadCache other;
      REQUIRE(other.init((path / "missing").string()));
      REQUIRE(path == getenv("COMMA_CACHE"));
    }
    REQUIRE(std::filesystem::exists(path / "segment"));
  }
  REQUIRE(!std::filesystem::exists(path));
  REQUIRE(getenv("COMMA_CACHE") == nullptr);

  ReplayDownloadCache failed;
  REQUIRE(!failed.init(path.string()));
  REQUIRE(getenv("COMMA_CACHE") == nullptr);
  if (existing) setenv("COMMA_CACHE", previous.c_str(), 1);
}

int main() {
  return run_native_test([] {
    test_route_ranges();
    test_download_cache();
  });
}
