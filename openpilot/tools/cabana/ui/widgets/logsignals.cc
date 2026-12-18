#include "tools/cabana/ui/widgets/logsignals.h"

#include <algorithm>
#include <cctype>

#include "imgui.h"

#include "tools/cabana/streams/abstractstream.h"
#include "tools/cabana/ui/chart/chartswidget.h"
#include "tools/cabana/utils/strings.h"

namespace {

constexpr size_t MAX_MATCHES = 2000;

bool containsNoCase(const std::string &haystack, const std::string &needle) {
  return std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end(),
                     [](char a, char b) { return std::tolower(a) == std::tolower(b); }) != haystack.end();
}

std::string currentValue(int index) {
  const LogSeries &s = can->logSeries().series(index);
  auto it = std::upper_bound(s.times.begin(), s.times.end(), can->currentSec());
  if (it == s.times.begin()) return "--";
  const double value = s.values[(it - s.times.begin()) - 1];
  return can->logSeries().signal(index)->formatValue(value, false);
}

}

LogSignalsWidget::LogSignalsWidget(ChartsWidget *charts) : charts_(charts) {
  connections_.push_back(can->logSeriesMerged.connect([this](const std::vector<int> &) { dirty_ = true; }));
}

std::string LogSignalsWidget::whatsThis() const {
  return "Log Signals\n"
         "Every field of the route's logs, by service.\n"
         "Click a field to plot it in a new chart, Shift+click to add it to the first chart.\n"
         "File > Load Layout opens the plotjuggler/jotpluggler layouts.";
}

bool LogSignalsWidget::listed(int series) const {
  const LogSeries &s = can->logSeries().series(series);
  if (s.times.empty() || s.path.find(':') != std::string::npos) return false;
  return show_deprecated_ || s.path.find("/deprecated/") == std::string::npos;
}

void LogSignalsWidget::rebuild() {
  root_ = Node{};
  const LogSeriesStore &store = can->logSeries();
  series_count_ = 0;
  for (int i = 0; i < (int)store.size(); ++i) {
    if (!listed(i)) continue;
    const LogSeries &s = store.series(i);
    Node *node = &root_;
    for (const std::string &part : utils::split(s.path.substr(1), '/')) {
      auto &child = node->children[part];
      if (!child) child = std::make_unique<Node>();
      node = child.get();
    }
    node->series = i;
    ++series_count_;
  }
  dirty_ = false;
}

void LogSignalsWidget::toggle(int series) {
  const std::string &path = can->logSeries().series(series).path;
  const bool merge = ImGui::GetIO().KeyShift;
  charts_->showLogSeries(path, !charts_->hasLogSeries(path), merge);
}

void LogSignalsWidget::drawLeaf(int series, const std::string &label) {
  ImGui::TableNextRow();
  ImGui::TableNextColumn();
  const bool plotted = charts_->hasLogSeries(can->logSeries().series(series).path);
  ImGui::PushID(series);
  if (ImGui::Selectable(label.c_str(), plotted, ImGuiSelectableFlags_SpanAllColumns)) toggle(series);
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", can->logSeries().series(series).path.c_str());
  ImGui::PopID();
  ImGui::TableNextColumn();
  ImGui::TextUnformatted(currentValue(series).c_str());
}

void LogSignalsWidget::drawNode(const Node &node, const std::string &label) {
  if (node.series >= 0 && node.children.empty()) {
    drawLeaf(node.series, label);
    return;
  }
  ImGui::TableNextRow();
  ImGui::TableNextColumn();
  const bool open = ImGui::TreeNodeEx(label.c_str(), ImGuiTreeNodeFlags_SpanAllColumns);
  ImGui::TableNextColumn();
  if (open) {
    if (node.series >= 0) drawLeaf(node.series, "(value)");
    for (const auto &[name, child] : node.children) drawNode(*child, name);
    ImGui::TreePop();
  }
}

void LogSignalsWidget::draw() {
  const bool rebuilt = dirty_;
  if (dirty_) rebuild();

  const char *deprecated_label = "Deprecated";
  const float checkbox_w = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x + ImGui::CalcTextSize(deprecated_label).x;
  ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - checkbox_w - ImGui::GetStyle().ItemSpacing.x);
  bool filter_changed = ImGui::InputTextWithHint("##log_filter", "Filter, e.g. vEgo or carState/steer", filter_, sizeof(filter_));
  ImGui::SameLine();
  if (ImGui::Checkbox(deprecated_label, &show_deprecated_)) {
    rebuild();
    filter_changed = true;
  }
  const std::string filter = filter_;
  if (filter_changed || rebuilt) {
    matches_.clear();
    const LogSeriesStore &store = can->logSeries();
    for (int i = 0; i < (int)store.size() && matches_.size() < MAX_MATCHES; ++i) {
      const LogSeries &s = store.series(i);
      if (listed(i) && containsNoCase(s.path, filter)) matches_.push_back(i);
    }
    std::sort(matches_.begin(), matches_.end(), [&](int a, int b) { return store.series(a).path < store.series(b).path; });
  }

  if (series_count_ == 0) {
    ImGui::TextDisabled(can->liveStreaming() ? "Log signals are available for routes" : "Loading log signals...");
    return;
  }

  const ImGuiTableFlags flags = ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV;
  if (ImGui::BeginTable("log_signals", 2, flags)) {
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("Field", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("-0000.0000").x);
    ImGui::TableHeadersRow();
    if (!filter.empty()) {
      ImGuiListClipper clipper;
      clipper.Begin((int)matches_.size());
      while (clipper.Step()) {
        for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
          drawLeaf(matches_[row], can->logSeries().series(matches_[row]).path);
        }
      }
    } else {
      for (const auto &[name, child] : root_.children) drawNode(*child, name);
    }
    ImGui::EndTable();
  }
}
