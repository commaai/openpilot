#include "tools/cabana/streams/logseries.h"

#include <cstdlib>

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string_view>
#include <utility>

#include <kj/exception.h>

#include "tools/cabana/utils/strings.h"

namespace log_extract {

namespace dbc { class Database; }

enum class CanServiceKind : uint8_t { Can, Sendcan };

struct RouteSeries {
  std::string path;
  std::vector<double> times;
  std::vector<double> values;
};

struct EnumInfo {
  std::vector<std::string> names;
  bool is_text = false;
  std::unordered_map<std::string, size_t> text_indices;

  double text_value(std::string text) {
    is_text = true;
    auto [it, inserted] = text_indices.try_emplace(text, names.size());
    if (inserted) names.push_back(std::move(text));
    return static_cast<double>(it->second);
  }
};

constexpr size_t INVALID_SLOT = std::numeric_limits<size_t>::max();

struct SeriesAccumulator {
  std::vector<RouteSeries> fixed_series;
  std::vector<RouteSeries> dynamic_series;
  std::unordered_map<std::string, size_t> dynamic_slots;
  std::unordered_map<std::string, std::vector<size_t>> list_scalar_slots;
  std::unordered_map<std::string, EnumInfo> enum_info;
};

__attribute__((noinline)) void append_fixed_scalar_point(RouteSeries *series, double tm, double value) {
  series->times.push_back(tm);
  series->values.push_back(value);
}

size_t ensure_dynamic_slot(const std::string &path, SeriesAccumulator *series) {
  auto [it, inserted] = series->dynamic_slots.try_emplace(path, series->dynamic_series.size());
  if (inserted) series->dynamic_series.push_back(RouteSeries{.path = path});
  return it->second;
}

RouteSeries *ensure_dynamic_series(const std::string &path, SeriesAccumulator *series) {
  return &series->dynamic_series[ensure_dynamic_slot(path, series)];
}

void append_dynamic_scalar_point(const std::string &path, double tm, double value, SeriesAccumulator *series) {
  append_fixed_scalar_point(ensure_dynamic_series(path, series), tm, value);
}

RouteSeries *ensure_list_scalar_series(const std::string &base_path, size_t index, SeriesAccumulator *series) {
  std::vector<size_t> &slots = series->list_scalar_slots[base_path];
  if (slots.size() <= index) slots.resize(index + 1, INVALID_SLOT);
  if (slots[index] == INVALID_SLOT) slots[index] = ensure_dynamic_slot(base_path + "/" + std::to_string(index), series);
  return &series->dynamic_series[slots[index]];
}

void append_text_point(RouteSeries *series, double tm, capnp::Text::Reader text, SeriesAccumulator *accumulator) {
  const double value = accumulator->enum_info[series->path].text_value(std::string(text.begin(), text.size()));
  append_fixed_scalar_point(series, tm, value);
}

void append_can_frame(CanServiceKind, uint8_t, uint32_t, uint16_t, capnp::Data::Reader, double, SeriesAccumulator *) {}
void decode_can_frame(const dbc::Database *, const std::string &, uint8_t, uint32_t, const uint8_t *, size_t, double,
                      SeriesAccumulator *) {}

#include "tools/cabana/streams/generated_log_extractors.h"

}

std::vector<LogSeries> LogSeriesStore::extract(const std::vector<Event> &events, uint64_t begin_mono_time) {
  static const std::vector<std::string> &fixed_paths = log_extract::static_event_fixed_paths();

  log_extract::SeriesAccumulator acc;
  acc.fixed_series.resize(fixed_paths.size());
  for (size_t i = 0; i < fixed_paths.size(); ++i) acc.fixed_series[i].path = fixed_paths[i];

  const double time_offset = begin_mono_time / 1e9;
  for (const Event &e : events) {
    if (e.eidx_segnum != -1 || e.which == cereal::Event::Which::CAN || e.which == cereal::Event::Which::SENDCAN) continue;
    try {
      capnp::FlatArrayMessageReader reader(e.data);
      log_extract::append_event_static_reader(e.which, reader.getRoot<cereal::Event>(), nullptr, true, time_offset, &acc);
    } catch (const kj::Exception &) {
    }
  }

  std::vector<LogSeries> out;
  auto take = [&](log_extract::RouteSeries &s) {
    if (s.times.empty()) return;
    LogSeries ls{.path = std::move(s.path), .times = std::move(s.times), .values = std::move(s.values)};
    if (auto it = acc.enum_info.find(ls.path); it != acc.enum_info.end()) {
      ls.enum_names = std::move(it->second.names);
      ls.text = it->second.is_text;
    }
    out.push_back(std::move(ls));
  };
  for (auto &s : acc.fixed_series) take(s);
  for (auto &s : acc.dynamic_series) take(s);
  return out;
}

std::vector<int> LogSeriesStore::merge(std::vector<LogSeries> &&batch) {
  std::vector<int> changed;
  changed.reserve(batch.size());
  for (LogSeries &src : batch) {
    const int index = ensure(src.path);
    LogSeries &dst = series_[index];

    if (src.text) {
      dst.text = true;
      for (double &v : src.values) {
        const std::string &name = src.enum_names[(size_t)v];
        auto it = std::find(dst.enum_names.begin(), dst.enum_names.end(), name);
        if (it == dst.enum_names.end()) it = dst.enum_names.insert(dst.enum_names.end(), name);
        v = double(it - dst.enum_names.begin());
      }
    } else if (dst.enum_names.empty()) {
      dst.enum_names = std::move(src.enum_names);
    }

    auto pos = std::upper_bound(dst.times.begin(), dst.times.end(), src.times.front());
    const auto offset = pos - dst.times.begin();
    dst.times.insert(pos, src.times.begin(), src.times.end());
    dst.values.insert(dst.values.begin() + offset, src.values.begin(), src.values.end());

    updateSignal(index);
    changed.push_back(index);
  }
  for (auto &[index, t] : derived_) {
    if (std::find(changed.begin(), changed.end(), t.source) != changed.end()) {
      updateDerived(index);
      changed.push_back(index);
    }
  }
  return changed;
}

void LogSeriesStore::updateDerived(int index) {
  const Transform &t = derived_.at(index);
  const LogSeries &src = series_[t.source];
  LogSeries &dst = series_[index];
  dst.times.clear();
  dst.values.clear();
  dst.enum_names = t.derivative ? std::vector<std::string>{} : src.enum_names;
  dst.text = !t.derivative && src.text;
  for (size_t i = t.derivative ? 1 : 0; i < src.times.size(); ++i) {
    double value = src.values[i];
    if (t.derivative) {
      const double dt = t.dt > 0 ? t.dt : src.times[i] - src.times[i - 1];
      if (dt <= 0) continue;
      value = (src.values[i] - src.values[i - 1]) / dt;
    }
    dst.times.push_back(src.times[i]);
    dst.values.push_back(value * t.scale + t.offset);
  }
  updateSignal(index);
}

int LogSeriesStore::find(const std::string &path) const {
  auto it = index_.find(path);
  return it != index_.end() ? it->second : -1;
}

int LogSeriesStore::ensure(const std::string &path) {
  auto [it, inserted] = index_.try_emplace(path, (int)series_.size());
  if (inserted) {
    series_.push_back(LogSeries{.path = path});
    signals_.emplace_back();
    cabana::Signal &sig = signals_.back();
    sig.name = path;
    sig.factor = 1.0;
    sig.offset = 0;
    sig.min = std::numeric_limits<double>::lowest();
    sig.max = std::numeric_limits<double>::max();
    const size_t hash = std::hash<std::string>{}(path);
    sig.color = CabanaColor::fromHsv((hash % 360) / 360.0f, 0.5f, 0.85f);
    updateSignal(it->second);

    if (const size_t colon = path.find(':'); colon != std::string::npos) {
      Transform t;
      for (const std::string &part : utils::split(path.substr(colon + 1), ':')) {
        const size_t eq = part.find('=');
        const std::string key = part.substr(0, eq);
        const double value = eq == std::string::npos ? 0 : std::strtod(part.c_str() + eq + 1, nullptr);
        if (key == "deriv") {
          t.derivative = true;
          t.dt = value;
        } else if (key == "scale") {
          t.scale = value;
        } else if (key == "offset") {
          t.offset = value;
        }
      }
      const int index = it->second;
      t.source = ensure(path.substr(0, colon));
      derived_[index] = t;
      updateDerived(index);
      return index;
    }
  }
  return it->second;
}

int LogSeriesStore::indexOf(const cabana::Signal *sig) const {
  for (size_t i = 0; i < signals_.size(); ++i) {
    if (&signals_[i] == sig) return (int)i;
  }
  return -1;
}

void LogSeriesStore::updateSignal(int index) {
  const LogSeries &s = series_[index];
  cabana::Signal &sig = signals_[index];
  sig.val_desc.clear();
  for (size_t i = 0; i < s.enum_names.size(); ++i) {
    if (!s.enum_names[i].empty()) sig.val_desc.emplace_back(double(i), s.enum_names[i]);
  }
  const bool integer = std::all_of(s.values.begin(), s.values.end(), [](double v) { return v == (int64_t)v; });
  sig.precision = integer ? 0 : 4;
}

void LogSeriesStore::clear() {
  derived_.clear();
  series_.clear();
  signals_.clear();
  index_.clear();
}
