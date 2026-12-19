#include "tools/cabana/ui/app.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <utility>

#include "imgui.h"
#include "imgui_internal.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "imgui_impl_opengl3_loader.h"
#include "implot.h"
#include <GLFW/glfw3.h>

#include "tools/cabana/settings.h"
#include "tools/cabana/ui/dialogs/messagebox.h"
#include "tools/cabana/ui/inistate.h"
#include "tools/cabana/ui/util.h"
#include "tools/cabana/ui/mainwin.h"
#include "tools/cabana/utils/util.h"

namespace {

std::atomic<bool> g_signal_exit{false};
std::vector<KeyEvent> g_key_events;
void keyCallback(GLFWwindow *window, int key, int scancode, int action, int mods) {
  ImGui_ImplGlfw_KeyCallback(window, key, scancode, action, mods);
  if (action == GLFW_PRESS) g_key_events.push_back({key, mods});
}

void hookViewportCallbacks() {
  for (ImGuiViewport *viewport : ImGui::GetPlatformIO().Viewports) {
    if (viewport->PlatformHandle == nullptr || viewport == ImGui::GetMainViewport()) continue;
    glfwSetKeyCallback((GLFWwindow *)viewport->PlatformHandle, keyCallback);
  }
}

// Dialogs float out into their own OS windows, so clicking another cabana window would raise it over
// the modals. Re-raise the whole modal stack, bottom to top, like native modal dialogs.
void keepModalsInFront() {
  ImGuiContext &g = *GImGui;
  ImGuiWindow *top_modal = ImGui::GetTopMostPopupModal();
  if (top_modal == nullptr) return;

  // the top-most modal and any popups above it (combos, menus) may hold focus
  int top_idx = -1;
  for (int i = 0; i < g.OpenPopupStack.Size; ++i) {
    if (g.OpenPopupStack[i].Window == top_modal) top_idx = i;
  }
  if (top_idx < 0) return;
  auto allowed = [&](ImGuiWindow *w) {
    for (int i = top_idx; i < g.OpenPopupStack.Size; ++i) {
      if (g.OpenPopupStack[i].Window == w) return true;
    }
    return false;
  };

  bool stolen = false;
  for (ImGuiViewport *viewport : ImGui::GetPlatformIO().Viewports) {
    GLFWwindow *w = (GLFWwindow *)viewport->PlatformHandle;
    if (w == nullptr || !glfwGetWindowAttrib(w, GLFW_FOCUSED)) continue;
    if (!allowed(static_cast<ImGuiViewportP *>(viewport)->Window)) stolen = true;
    break;
  }
  if (!stolen) return;

  for (int i = 0; i <= top_idx; ++i) {
    ImGuiWindow *w = g.OpenPopupStack[i].Window;
    if (w == nullptr || !(w->Flags & ImGuiWindowFlags_Modal) || w->Viewport == nullptr) continue;
    if (w->Viewport->Window != w || w->Viewport->PlatformHandle == nullptr) continue;  // own OS window only
    glfwFocusWindow((GLFWwindow *)w->Viewport->PlatformHandle);
  }
}

void glfwErrorCallback(int error, const char *description) {
  fprintf(stderr, "GLFW error %d: %s\n", error, description);
}

void paceFrame() {
  using clock = std::chrono::steady_clock;
  static clock::duration period = [] {
    GLFWmonitor *monitor = glfwGetPrimaryMonitor();
    const GLFWvidmode *mode = monitor != nullptr ? glfwGetVideoMode(monitor) : nullptr;
    int hz = (mode != nullptr && mode->refreshRate > 0) ? mode->refreshRate : 60;
    return std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(1.0 / hz));
  }();
  static clock::time_point next = clock::now();
  next += period;
  auto now = clock::now();
  if (next < now) {
    next = now;  // fell behind (slow frame or hidden window): don't try to catch up
    return;
  }
  std::this_thread::sleep_until(next);
}

void renderFrame(GLFWwindow *window, MainWindow *win) {
  glfwPollEvents();
  utils::drainMainThreadQueue();

  int fb_w = 0, fb_h = 0;
  glfwGetFramebufferSize(window, &fb_w, &fb_h);

  ImGui_ImplOpenGL3_NewFrame();
  ImGui_ImplGlfw_NewFrame();
  ImGui::NewFrame();
  win->draw();
  ImGui::Render();

  const ImVec4 &bg = ImGui::GetStyle().Colors[ImGuiCol_WindowBg];
  glViewport(0, 0, fb_w, fb_h);
  glClearColor(bg.x, bg.y, bg.z, 1.0f);
  glClear(GL_COLOR_BUFFER_BIT);
  ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

  if (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) {
    GLFWwindow *backup_context = glfwGetCurrentContext();
    ImGui::UpdatePlatformWindows();
    hookViewportCallbacks();
    keepModalsInFront();
    ImGui::RenderPlatformWindowsDefault();
    glfwMakeContextCurrent(backup_context);
  }
  glfwSwapBuffers(window);
  paceFrame();
}

class GlfwRuntime {
public:
  GlfwRuntime() {
    glfwSetErrorCallback(glfwErrorCallback);
#ifdef __APPLE__
    setMacAppName("Cabana");
#endif
    if (!glfwInit()) throw std::runtime_error("glfwInit failed");
    set_glfw_alive(true);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#endif
    // Restore geometry and render the initial layout before mapping the window.
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    window_ = glfwCreateWindow(1600, 900, "Cabana", nullptr, nullptr);
    if (window_ == nullptr) {
      set_glfw_alive(false);
      glfwTerminate();
      throw std::runtime_error("glfwCreateWindow failed");
    }
    glfwMakeContextCurrent(window_);
    glfwSwapInterval(0);
  }

  ~GlfwRuntime() {
    if (window_ != nullptr) glfwDestroyWindow(window_);
    set_glfw_alive(false);
    glfwTerminate();
  }

  GlfwRuntime(const GlfwRuntime &) = delete;
  GlfwRuntime &operator=(const GlfwRuntime &) = delete;
  GLFWwindow *window() const { return window_; }

private:
  GLFWwindow *window_ = nullptr;
};

class ImGuiRuntime {
public:
  explicit ImGuiRuntime(GLFWwindow *window) : window_(window) {
    IMGUI_CHECKVERSION();
    ctx_ = ImGui::CreateContext();
    plot_ctx_ = ImPlot::CreateContext();
    makeCurrent();
    ImGuiIO &io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    if (glfwGetPrimaryMonitor() != nullptr) io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
    io.ConfigViewportsNoDecoration = true;
    io.ConfigDockingTransparentPayload = true;
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    try {
      activate(window);
    } catch (...) {
      ImPlot::DestroyContext(plot_ctx_);
      ImGui::DestroyContext(ctx_);
      throw;
    }
  }

  ~ImGuiRuntime() {
    deactivate();
    ImPlot::DestroyContext(plot_ctx_);
    ImGui::DestroyContext(ctx_);
  }

  void makeCurrent() {
    ImGui::SetCurrentContext(ctx_);
    ImPlot::SetCurrentContext(plot_ctx_);
  }

  void activate(GLFWwindow *window) {
    if (active_) return;
    glfwMakeContextCurrent(window);
    makeCurrent();
    if (!ImGui_ImplGlfw_InitForOpenGL(window, true)) throw std::runtime_error("ImGui_ImplGlfw_InitForOpenGL failed");
    glfwSetKeyCallback(window, keyCallback);
    if (!ImGui_ImplOpenGL3_Init("#version 330")) {
      ImGui_ImplGlfw_Shutdown();
      throw std::runtime_error("ImGui_ImplOpenGL3_Init failed");
    }
    active_ = true;
  }

  void deactivate() {
    if (!active_) return;
    if (window_ != nullptr) glfwMakeContextCurrent(window_);
    makeCurrent();
    g_key_events.clear();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    active_ = false;
  }

  ImGuiRuntime(const ImGuiRuntime &) = delete;
  ImGuiRuntime &operator=(const ImGuiRuntime &) = delete;

private:
  GLFWwindow *window_ = nullptr;
  ImGuiContext *ctx_ = nullptr;
  ImPlotContext *plot_ctx_ = nullptr;
  bool active_ = false;
};

}  // namespace

std::vector<KeyEvent> takeKeyEvents() {
  return std::exchange(g_key_events, {});
}

int run(std::unique_ptr<AbstractStream> stream, StreamLoader stream_loader, const std::string &dbc_file,
        std::optional<PlotHostState> initial_plots) {
  try {
    // SIGINT/SIGTERM close all windows (which may ask about unsaved changes), then exit
    UnixSignalHandler signal_handler([]() { g_signal_exit = true; });

    GlfwRuntime glfw;
    ImGuiRuntime imgui(glfw.window());
    loadFonts();
    applyTheme(settings.theme);
    inistate::addSettingsHandler();
    inistate::load();
    inistate::applyWindowGeometry(glfw.window());
    const bool cli_sized = initial_plots && (initial_plots->width > 0 || initial_plots->height > 0);
    if (cli_sized) {
      glfwRestoreWindow(glfw.window());
      int cur_w = 1600, cur_h = 900;
      glfwGetWindowSize(glfw.window(), &cur_w, &cur_h);
      glfwSetWindowSize(glfw.window(), initial_plots->width > 0 ? initial_plots->width : cur_w,
                        initial_plots->height > 0 ? initial_plots->height : cur_h);
    }

    // Declare plots before win so win destroys its GL textures while a GL3 backend is still loaded on unwind.
    std::unique_ptr<PlotWorkspace> plots;
    MainWindow win(glfw.window(), std::move(stream), std::move(stream_loader), dbc_file, initial_plots.has_value());
    win.setSkipSaveGeometry(cli_sized);
    bool in_plots = false;
    std::optional<std::string> pending_plot_layout;
    win.on_open_plots = [&](const std::string &layout) { pending_plot_layout = layout; };
    auto on_before_stream = [&]() {
      if (can && !can->liveStreaming()) {
        imgui.makeCurrent();
        win.closeStream();
      }
    };

    auto enterPlots = [&](const PlotHostState &state, bool from_menu) {
      if (state.stream && can && !can->liveStreaming()) win.closeStream();
      const bool created = !plots;
      if (created) {
        try {
          plots = std::make_unique<PlotWorkspace>(state, on_before_stream);
        } catch (const std::exception &e) {
          if (from_menu) {
            MessageBox::warning("Log Plots", e.what());
            return;
          }
          throw;
        }
      }
      win.setPlotsActive(true);
      imgui.deactivate();
      try {
        plots->activate(glfw.window());
      } catch (const std::exception &e) {
        imgui.activate(glfw.window());
        win.setPlotsActive(false);
        if (from_menu) {
          MessageBox::warning("Log Plots", e.what());
          return;
        }
        throw;
      }
      if (!created) plots->syncFromHost(state);
      in_plots = true;
      glfwSetWindowTitle(glfw.window(), plots->windowTitle().c_str());
    };
    auto leavePlots = [&](bool sync_to_can) {
      PlotHostState state = sync_to_can ? plots->exportState() : PlotHostState{};
      plots->deactivate();
      imgui.activate(glfw.window());
      in_plots = false;
      win.setPlotsActive(false);
      if (sync_to_can) win.syncFromPlots(state);
      win.updateWindowTitle();
    };
    auto requestClose = [&]() {
      if (in_plots) {
        imgui.makeCurrent();
        win.close();
        if (!win.exited()) leavePlots(false);
      } else {
        win.close();
      }
    };

    if (initial_plots) {
      enterPlots(*initial_plots, false);
      plots->renderFrame(glfw.window());
    } else {
      renderFrame(glfw.window(), &win);
    }
    glfwShowWindow(glfw.window());
    while (!win.exited()) {
      bool want_close = false;
      if (g_signal_exit.exchange(false)) {
        printf("\nexiting...\n");
        want_close = true;
      } else if (glfwWindowShouldClose(glfw.window())) {
        glfwSetWindowShouldClose(glfw.window(), GLFW_FALSE);
        want_close = true;
      }
      if (want_close) {
        requestClose();
        if (win.exited()) break;
      }
      if (in_plots) {
        imgui.makeCurrent();
        utils::drainMainThreadQueue();
        PlotFrameResult res = plots->renderFrame(glfw.window());
        paceFrame();
        if (res.request_close) {
          requestClose();
        } else if (res.request_switch_to_can) {
          leavePlots(true);
        }
      } else {
        renderFrame(glfw.window(), &win);
        if (pending_plot_layout.has_value()) {
          std::string layout = std::move(*pending_plot_layout);
          pending_plot_layout.reset();
          PlotHostState state = win.exportPlotState(layout);
          if (can && !can->liveStreaming()) can->pause(true);
          enterPlots(state, true);
        }
      }
    }
    return 0;
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
