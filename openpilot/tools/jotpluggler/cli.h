#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

struct GLFWwindow;

struct PlotHostState {
  std::string layout;
  std::string route_name;
  std::string data_dir;
  std::string dbc;
  bool stream = false;
  bool adopted_plot_stream = false;
  bool migrate = true;
  bool sync_load = false;
  std::string stream_address = "127.0.0.1";
  std::string host_bridged_can_address;
  double stream_buffer_seconds = 30.0;
  std::optional<double> time;
  std::optional<double> mono_time;
  std::optional<bool> paused;
  int width = 0;
  int height = 0;
};

struct PlotFrameResult { bool request_close = false, request_switch_to_can = false; };

class PlotWorkspace {
public:
  explicit PlotWorkspace(const PlotHostState &initial, std::function<void()> on_before_stream = {});
  ~PlotWorkspace();
  PlotWorkspace(const PlotWorkspace &) = delete;
  PlotWorkspace &operator=(const PlotWorkspace &) = delete;
  void activate(GLFWwindow *window);
  void deactivate();
  void syncFromHost(const PlotHostState &state);
  PlotHostState exportState() const;
  PlotFrameResult renderFrame(GLFWwindow *window);
  std::string windowTitle() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

std::vector<std::string> available_layout_names();
std::string resolve_dbc_spec(const std::string &spec);
void set_glfw_alive(bool alive);
std::optional<int> parse_plotter_args(int argc, char *argv[], bool cabana, PlotHostState *out_state);
int run_plotter(int argc, char *argv[], bool cabana);
