#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tools/cabana/core/observable.h"

class ChartsWidget;

class LogSignalsWidget {
public:
  explicit LogSignalsWidget(ChartsWidget *charts);
  void draw();
  std::string whatsThis() const;

private:
  struct Node {
    std::map<std::string, std::unique_ptr<Node>> children;
    int series = -1;
  };

  bool listed(int series) const;
  void rebuild();
  void drawNode(const Node &node, const std::string &label);
  void drawLeaf(int series, const std::string &label);
  void toggle(int series);

  ChartsWidget *charts_;
  Node root_;
  std::vector<int> matches_;
  char filter_[256] = {};
  bool dirty_ = true;
  bool show_deprecated_ = false;
  size_t series_count_ = 0;
  Connections connections_;
};
