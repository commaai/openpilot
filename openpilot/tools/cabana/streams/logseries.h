#pragma once

#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

#include "tools/cabana/dbc/dbc.h"
#include "tools/replay/logreader.h"

struct LogSeries {
  std::string path;
  std::vector<double> times;
  std::vector<double> values;
  std::vector<std::string> enum_names;
  bool text = false;
};

class LogSeriesStore {
public:
  static std::vector<LogSeries> extract(const std::vector<Event> &events, uint64_t begin_mono_time);

  std::vector<int> merge(std::vector<LogSeries> &&batch);

  int find(const std::string &path) const;
  int ensure(const std::string &path);
  size_t size() const { return series_.size(); }
  const LogSeries &series(int index) const { return series_[index]; }
  const cabana::Signal *signal(int index) const { return &signals_[index]; }
  int indexOf(const cabana::Signal *sig) const;
  void clear();

private:
  struct Transform {
    int source = -1;
    bool derivative = false;
    double dt = 0;
    double scale = 1;
    double offset = 0;
  };
  void updateSignal(int index);
  void updateDerived(int index);

  std::unordered_map<int, Transform> derived_;

  std::deque<LogSeries> series_;
  std::deque<cabana::Signal> signals_;
  std::unordered_map<std::string, int> index_;
};

inline bool isLogSeriesId(const MessageId &id) { return id.source == LOG_SOURCE; }
