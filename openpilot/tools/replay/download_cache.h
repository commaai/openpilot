#pragma once

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <string>

// The Python download helpers inherit COMMA_CACHE. On device, keep their files
// out of the small /tmp tmpfs and discard only the directory this run created.
class ReplayDownloadCache {
public:
  ReplayDownloadCache() = default;
  ReplayDownloadCache(const ReplayDownloadCache &) = delete;
  ReplayDownloadCache &operator=(const ReplayDownloadCache &) = delete;

  bool init(const std::string &root) {
    if (const char *cache = getenv("COMMA_CACHE"); cache && *cache) return true;

    std::string path = root + "/replay-XXXXXX";
    if (!mkdtemp(path.data())) return false;
    directory_ = path;
    return setenv("COMMA_CACHE", directory_.c_str(), 1) == 0;
  }

  ~ReplayDownloadCache() {
    if (directory_.empty()) return;
    unsetenv("COMMA_CACHE");
    std::error_code ec;
    std::filesystem::remove_all(directory_, ec);
  }

private:
  std::string directory_;
};
