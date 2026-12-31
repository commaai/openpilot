#include "tools/cabana/ui/mainwin.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "imgui.h"
#include "imgui_internal.h"
#include <GLFW/glfw3.h>

#include "common/util.h"
#include "json11/json11.hpp"
#include "tools/cabana/commands.h"
#include "tools/cabana/settings.h"
#include "tools/cabana/streams/devicestream.h"
#include "tools/cabana/streams/replaystream.h"
#include "tools/cabana/ui/app.h"
#include "tools/cabana/ui/dialogs/filedialog.h"
#include "tools/cabana/ui/dialogs/messagebox.h"
#include "tools/cabana/ui/inistate.h"
#include "tools/cabana/ui/threadpool.h"
#include "tools/cabana/ui/tools/findsignal.h"
#include "tools/cabana/ui/tools/findsimilarbits.h"
#include "tools/cabana/ui/util.h"
#include "tools/cabana/utils/export.h"
#include "tools/cabana/utils/util.h"
#include "tools/replay/py_tools.h"
#include "tools/replay/util.h"

namespace {
// dock window ids (the visible titles change, the part after ### is the identity)
constexpr const char *VIDEO_PANEL = "###VideoPanel";
constexpr const char *CENTER_PANEL = "Signals###CenterWidget";
constexpr const char *CHARTS_WINDOW = "Charts###ChartsWindow";

void seekStream(AbstractStream *s, std::optional<double> t, std::optional<double> mono, std::optional<bool> paused) {
  if (mono && s->beginMonoTime() > 0) s->seekTo(*mono - static_cast<double>(s->beginMonoTime()) / 1.0e9);
  else if (t) s->seekTo(s->minSeconds() + *t);
  if (paused) s->pause(*paused);
}

bool isLocalAddr(const std::string &addr) {
  return addr.empty() || addr == "127.0.0.1" || addr == "localhost";
}
}  // namespace

MainWindow::MainWindow(GLFWwindow *window, std::unique_ptr<AbstractStream> stream, StreamLoader stream_loader,
                       const std::string &dbc_file, bool start_in_plots) : window_(window) {
  can = &dummy_;
  messages_visible_ = inistate::main_window.messages_visible;
  video_visible_ = inistate::main_window.video_visible;
  charts_visible_ = inistate::main_window.charts_visible;
  loadFingerprints();
  std::error_code ec;
  for (const auto &entry : std::filesystem::directory_iterator(OPENDBC_FILE_PATH, ec)) {
    if (entry.is_regular_file() && entry.path().extension() == ".dbc") {
      opendbc_names_.push_back(entry.path().filename().string());
    }
  }
  std::sort(opendbc_names_.begin(), opendbc_names_.end());

  // download handlers are called from download threads
  installDownloadProgressHandler([this](uint64_t cur, uint64_t total, bool success) {
    utils::runOnMainThread([this, cur, total, success]() { updateDownloadProgress(cur, total, success); });
  });
  installMessageHandler([this](ReplyMsgType type, const std::string &msg) {
    utils::runOnMainThread([this, msg]() { showStatusMessage(msg, 2000); });
  });

  connections_.push_back(dbc()->fileChanged.connect([this]() { dbcFileChanged(); }));
  connections_.push_back(UndoStack::instance()->cleanChanged.connect([this](bool clean) {
    window_modified_ = !clean;
    updateWindowTitle();
  }));

  startup_stream_ = std::move(stream);
  startup_loader_ = std::move(stream_loader);
  if (start_in_plots && !startup_loader_ && !startup_stream_) {
    openStream(std::make_unique<DummyStream>(), dbc_file);
  } else {
    nextFrame([this, dbc_file]() {
      if (startup_loader_) {
        loadStartupStream(dbc_file);
      } else {
        startup_stream_ ? openStream(std::move(startup_stream_), dbc_file) : selectAndOpenStream();
      }
    });
  }
}

void MainWindow::loadFingerprints() {
  std::ifstream json_file((executableDir() / "dbc/car_fingerprint_to_dbc.json"));
  if (!json_file) return;
  const std::string contents{std::istreambuf_iterator<char>(json_file), std::istreambuf_iterator<char>()};
  std::string err;
  auto doc = json11::Json::parse(contents, err);
  if (!err.empty() || !doc.is_object()) return;
  for (const auto &kv : doc.object_items()) {
    if (kv.second.is_string()) {
      fingerprint_to_dbc_.emplace(kv.first, kv.second.string_value());
    }
  }
}

void MainWindow::drawFileMenu() {
  const bool has_stream = hasStream();
  if (dropdown::Item("Open Stream...")) selectAndOpenStream();
  if (dropdown::Item("Close Stream", nullptr, false, has_stream)) closeStream();
  if (dropdown::Item("Export to CSV...", nullptr, false, has_stream)) exportToCSV();
  if (dropdown::BeginMenu("Log Plots")) {
    if (ImGui::IsWindowAppearing()) plot_layouts_ = available_layout_names();
    if (dropdown::Item("Open") && on_open_plots) on_open_plots({});
    if (!plot_layouts_.empty()) ImGui::Separator();
    for (const auto &name : plot_layouts_) {
      if (dropdown::Item(name.c_str()) && on_open_plots) on_open_plots(name);
    }
    dropdown::EndMenu();
  }
  ImGui::Separator();

  if (dropdown::Item("New DBC File", shortcut("N").c_str())) newFile();
  if (dropdown::Item("Open DBC File...", shortcut("O").c_str())) openFile();

  if (dropdown::BeginMenu("Manage DBC Files", has_stream)) {
    drawManageDBCsMenu();
    dropdown::EndMenu();
  }
  if (dropdown::BeginMenu("Open Recent")) {
    drawRecentFilesMenu();
    dropdown::EndMenu();
  }

  ImGui::Separator();
  if (dropdown::BeginMenu("Load DBC from commaai/opendbc")) {
    for (const auto &name : opendbc_names_) {
      if (dropdown::Item(name.c_str())) loadDBCFromOpendbc(name);
    }
    dropdown::EndMenu();
  }
  if (dropdown::Item("Load DBC from Clipboard")) loadFromClipboard();

  ImGui::Separator();
  const int cnt = dbc()->nonEmptyDBCCount();
  const std::string save_text = cnt > 1 ? "Save " + std::to_string(cnt) + " DBCs..." : "Save DBC...";
  if (dropdown::Item(save_text.c_str(), shortcut("S").c_str(), false, cnt > 0)) save();
  if (dropdown::Item("Save DBC As...", shortcut("Shift+S").c_str(), false, cnt == 1)) saveAs();
  // TODO: Support clipboard for multiple files
  if (dropdown::Item("Copy DBC to Clipboard", nullptr, false, cnt == 1)) saveToClipboard();

  ImGui::Separator();
  if (dropdown::Item("Settings...")) openSettings();

  ImGui::Separator();
  if (dropdown::Item("Exit", shortcut("Q").c_str())) close();
}

void MainWindow::drawMenuBar() {
  // Avoid a double border with the separator drawn below.
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
  const bool open = ImGui::BeginMainMenuBar();
  ImGui::PopStyleVar();
  if (!open) return;
  if (dropdown::BeginMenu("File")) {
    drawFileMenu();
    dropdown::EndMenu();
  }

  if (dropdown::BeginMenu("Edit")) {
    auto stack = UndoStack::instance();
    const std::string undo_text = stack->canUndo() ? "Undo " + stack->undoText() : "Undo";
    const std::string redo_text = stack->canRedo() ? "Redo " + stack->redoText() : "Redo";
    if (dropdown::Item(undo_text.c_str(), shortcut("Z").c_str(), false, stack->canUndo())) stack->undo();
    if (dropdown::Item(redo_text.c_str(), shortcut("Shift+Z").c_str(), false, stack->canRedo())) stack->redo();
    dropdown::EndMenu();
  }

  if (dropdown::BeginMenu("View")) {
    if (dropdown::Item("Full Screen", shortcut("F11").c_str())) toggleFullScreen();
    ImGui::Separator();
    dropdown::Item(messages_widget_ ? messages_widget_->title().c_str() : "MESSAGES", nullptr, &messages_visible_);
    dropdown::Item(videoPanelTitle(), nullptr, &video_visible_);
    dropdown::Item("Charts", nullptr, &charts_visible_);
    ImGui::Separator();
    if (dropdown::Item("Reset Window Layout")) {
      messages_visible_ = video_visible_ = charts_visible_ = true;
      reset_layout_ = true;
    }
    dropdown::EndMenu();
  }

  if (dropdown::BeginMenu("Tools", hasStream())) {
    if (dropdown::Item("Find Similar Bits")) findSimilarBits();
    if (dropdown::Item("Find Signal")) findSignal();
    dropdown::EndMenu();
  }

  if (dropdown::BeginMenu("Help")) {
    if (dropdown::Item("Help", "F1")) toggleHelp();
    dropdown::EndMenu();
  }
  if (ImGui::MenuItem("Log Plots") && on_open_plots) on_open_plots({});
  const ImVec2 min = ImGui::GetWindowPos();
  const ImVec2 max(min.x + ImGui::GetWindowWidth(), min.y + ImGui::GetWindowHeight());
  ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(min.x, max.y - 1.0f), max, ImGui::GetColorU32(ImGuiCol_Border));
  ImGui::EndMainMenuBar();
}

void MainWindow::createDockWidgets() {
  widget_connections_.clear();
  messages_widget_ = std::make_unique<MessagesWidget>();
  widget_connections_.push_back(messages_widget_->msgSelectionChanged.connect([this](const MessageId &id) { center_widget_.setMessage(id); }));

  charts_widget_ = std::make_unique<ChartsWidget>();
  center_widget_.setChartsWidget(charts_widget_.get());
  video_widget_ = std::make_unique<VideoWidget>();
}

void MainWindow::showStatusMessage(const std::string &msg, int timeout_ms) {
  status_bar_.message = msg;
  status_bar_.message_until = timeout_ms > 0 ? ImGui::GetTime() + timeout_ms / 1000.0 : 0;
}

void MainWindow::updateWindowTitle() {
  if (plots_active_) return;
  std::string title;
  for (auto f : dbc()->nonEmptyDBCFiles()) {
    if (!title.empty()) title += " | ";
    title += "(" + toString(dbc()->sources(f)) + ") " + f->name();
  }
  if (window_modified_) title += "*";
  if (hasStream()) {
    const std::string stream_title = can->liveStreaming() ? videoPanelTitle() : can->routeName();
    title = title.empty() ? stream_title : stream_title + " \xe2\x80\x94 " + title;
  }
  if (!title.empty()) title += " \xe2\x80\x94 ";  // em dash separator
  title += "Cabana";
  glfwSetWindowTitle(window_, title.c_str());
}

void MainWindow::dbcFileChanged() {
  UndoStack::instance()->clear();
  updateWindowTitle();
  nextFrame([this]() { restoreSessionState(); });
}

void MainWindow::selectAndOpenStream() {
  stream_selector_.open([this](std::unique_ptr<AbstractStream> stream, const std::string &dbc_file) {
    if (stream) {
      openStream(std::move(stream), dbc_file);
    } else if (!stream_) {
      openStream(std::make_unique<DummyStream>());
    }
  });
}

// the route file listing hits the comma API, so the loader runs on a worker behind the window
void MainWindow::loadStartupStream(const std::string &dbc_file, std::optional<PendingPlotSeek> seek,
                                   const std::string &route_label, const std::string &dir_label) {
  const uint64_t gen = ++load_gen_;
  loading_route_ = route_label;
  loading_data_dir_ = dir_label;
  loading_seek_ = seek;
  wait_dlg_.text = "Loading route...";
  wait_dlg_.value = 0;
  wait_dlg_.open = true;
  wait_dlg_.show_at = ImGui::GetTime() + 4.0;  // minimum duration before the dialog shows
  ThreadPool::instance().run([this, gen, dbc_file, seek, loader = std::move(startup_loader_)]() {
    AbstractStream *loaded = nullptr;
    std::string error;
    try {
      loaded = loader().release();
    } catch (const std::exception &e) {
      // the pool swallows exceptions, so the wait dialog would spin forever
      error = e.what();
    }
    utils::runOnMainThread([this, gen, dbc_file, seek, loaded, error]() {
      std::unique_ptr<AbstractStream> stream(loaded);
      if (gen != load_gen_) return;
      loading_route_.clear();
      loading_data_dir_.clear();
      loading_seek_.reset();
      wait_dlg_.open = false;
      if (!error.empty()) {
        fprintf(stderr, "%s\n", error.c_str());
        MessageBox::warning("Failed to load route", error);
      }
      if (stream) {
        openStreamInternal(std::move(stream), dbc_file, seek, false);
      } else {
        openStreamInternal(std::make_unique<DummyStream>(), {}, std::nullopt, false);
      }
    });
  });
}

void MainWindow::closeStream() {
  openStream(std::make_unique<DummyStream>());
  if (dbc()->nonEmptyDBCCount() > 0) {
    dbc()->fileChanged();
  }
  showStatusMessage("Stream closed");
}

void MainWindow::exportToCSV() {
  std::string dir = settings.last_dir + "/" + can->routeName() + ".csv";
  FileDialog::getSaveFileName("Export stream to CSV file", dir, ".csv", [](const std::string &fn) {
    if (!fn.empty()) {
      utils::exportToCSV(fn);
    }
  });
}

void MainWindow::newFile(SourceSet s) {
  closeFile(s, [s]() { dbc()->open(s, std::string(""), std::string("")); });
}

void MainWindow::openFile(SourceSet s) {
  remindSaveChanges([this, s]() {
    FileDialog::getOpenFileName("Open File", settings.last_dir, ".dbc", [this, s](const std::string &fn) {
      if (!fn.empty()) {
        loadFile(fn, s);
      }
    });
  });
}

void MainWindow::loadFile(const std::string &fn, SourceSet s, std::function<void()> then) {
  if (!fn.empty()) {
    closeFile(s, [this, fn, s, then]() {
      std::string error;
      if (dbc()->open(s, fn, &error)) {
        updateRecentFiles(fn);
        showStatusMessage("DBC file " + fn + " loaded", 2000);
        if (then) then();
      } else {
        MessageBox::warning("Failed to load DBC file", "Failed to parse DBC file " + fn, error, then);
      }
    });
  } else if (then) {
    then();
  }
}

void MainWindow::loadDBCFromOpendbc(const std::string &name) {
  loadFile(std::string(OPENDBC_FILE_PATH) + "/" + name);
}

void MainWindow::loadFromClipboard(SourceSet s, bool close_all) {
  std::string text;
  if (!utils::getClipboardText(&text)) {
    MessageBox::warning("Load from Clipboard", "No clipboard tool found. Install xclip (X11) or wl-clipboard (Wayland).");
    return;
  }
  if (text.empty()) {
    MessageBox::warning("Load from Clipboard", "Clipboard is empty.");
    return;
  }

  closeFile(s, [s, text]() {
    std::string error;
    bool ret = dbc()->open(s, std::string(""), text, &error);
    if (ret && dbc()->nonEmptyDBCCount() > 0) {
      MessageBox::information("Load from Clipboard", "DBC loaded successfully.");
    } else {
      MessageBox::warning("Failed to load DBC from clipboard", "Make sure the clipboard contains correctly formatted DBC text.", error);
    }
  });
}

MainWindow::~MainWindow() {
  installDownloadProgressHandler(nullptr);
  installMessageHandler(nullptr);
  releaseStream();
  can = nullptr;
}

// the tool dialogs are connected into the messages widget, and the video widget's RouteInfoDlg keeps a raw
// pointer to the replay, so the dialogs go first and the widgets before the stream; the stream's destructor
// joins the threads that read the global `can`
void MainWindow::releaseStream() {
  tool_dialogs_.clear();
  wait_dlg_.connection.disconnect();
  wait_dlg_.open = false;
  widget_connections_.clear();
  charts_widget_.reset();
  video_widget_.reset();
  center_widget_.clear();
  messages_widget_.reset();
  stream_connections_.clear();
  active_plot_seek_.reset();
  adopted_plot_stream_ = false;
  stream_.reset();
  can = &dummy_;
}

void MainWindow::openStream(std::unique_ptr<AbstractStream> stream, const std::string &dbc_file) {
  ++load_gen_;
  loading_route_.clear();
  loading_data_dir_.clear();
  loading_seek_.reset();
  openStreamInternal(std::move(stream), dbc_file, std::nullopt, false);
}

void MainWindow::openStreamInternal(std::unique_ptr<AbstractStream> stream, const std::string &dbc_file,
                                    std::optional<PendingPlotSeek> seek, bool adopted_plot_stream) {
  if (auto *rs = dynamic_cast<ReplayStream *>(stream.get())) {
    last_replay_flags_ = rs->replayFlags();
    last_auto_source_ = rs->autoSource();
  }
  releaseStream();
  active_plot_seek_ = seek;
  adopted_plot_stream_ = adopted_plot_stream;
  startStream(std::move(stream), dbc_file);
}

void MainWindow::startStream(std::unique_ptr<AbstractStream> stream, const std::string &dbc_file) {
  stream_ = std::move(stream);
  can = stream_.get();
  stream_connections_.push_back(can->error.connect([](const std::string &msg) {
    MessageBox::warning("Error", msg);
  }));
  stream_connections_.push_back(can->eventsMerged.connect([this](const MessageEventsMap &) { applyPendingPlotSeek(); }));
  can->start();
  if (plots_active_ && !can->liveStreaming()) can->pause(true);
  applyPendingPlotSeek();
  updateWindowTitle();

  loadFile(dbc_file, SOURCE_ALL, [this]() {
    showStatusMessage("Stream [" + can->routeName() + "] started", 2000);
    createDockWidgets();

    // Don't overwrite already loaded DBC
    if (!dbc()->nonEmptyDBCCount()) {
      newFile();
    }

    stream_connections_.push_back(can->eventsMerged.connect([this](const MessageEventsMap &) { eventsMerged(); }));

    if (hasStream()) {
      wait_dlg_.text = can->liveStreaming() ? "Waiting for the live stream to start..." : "Loading segment data...";
      wait_dlg_.value = 0;
      wait_dlg_.open = true;
      wait_dlg_.show_at = ImGui::GetTime() + 4.0;  // minimum duration before the dialog shows
      wait_dlg_.connection = can->eventsMerged.connect([this](const MessageEventsMap &) {
        wait_dlg_.open = false;
        wait_dlg_.connection.disconnect();
      });
    }
  });
}

void MainWindow::eventsMerged() {
  const std::string fingerprint = can->carFingerprint();
  if (!can->liveStreaming() && std::exchange(car_fingerprint_, fingerprint) != fingerprint) {
    // Don't overwrite already loaded DBC
    auto it = fingerprint_to_dbc_.find(car_fingerprint_);
    if (!dbc()->nonEmptyDBCCount() && it != fingerprint_to_dbc_.end()) {
      nextFrame([this, dbc_name = it->second]() { loadDBCFromOpendbc(dbc_name + ".dbc"); });
    }
  }
}

void MainWindow::applyPendingPlotSeek() {
  if (active_plot_seek_ && !can->liveStreaming() && (can->beginMonoTime() > 0 || !active_plot_seek_->mono_time)) {
    const auto seek = *std::exchange(active_plot_seek_, std::nullopt);
    seekStream(can, seek.time, seek.mono_time, seek.paused);
  }
}

PlotHostState MainWindow::exportPlotState(const std::string &layout) const {
  PlotHostState state{.layout = layout};
  if (const auto files = dbc()->nonEmptyDBCFiles(); !files.empty()) state.dbc = files.front()->filename;
  if (!loading_route_.empty()) {
    state.route_name = loading_route_;
    state.data_dir = loading_data_dir_;
    if (loading_seek_) {
      state.time = loading_seek_->time;
      state.mono_time = loading_seek_->mono_time;
    }
    return state;
  }
  if (const auto *rs = dynamic_cast<const ReplayStream *>(can); rs && rs->getReplay()) {
    const Route &r = rs->getReplay()->route();
    state.route_name = r.originalName().empty() ? r.name() : r.originalName();
    state.data_dir = r.dir();
    const double sec = rs->currentSec();
    if (rs->beginMonoTime() > 0) {
      state.time = sec;
      state.mono_time = static_cast<double>(rs->beginMonoTime()) / 1.0e9 + sec;
    } else {
      state.time = std::max(0.0, sec - rs->minSeconds());
    }
    state.paused = rs->isPaused();
  } else if (const auto *ds = dynamic_cast<const DeviceStream *>(can)) {
    state.stream = true;
    state.stream_address = isLocalAddr(ds->address()) ? "127.0.0.1" : ds->address();
    state.adopted_plot_stream = adopted_plot_stream_;
    if (!isLocalAddr(ds->address())) state.host_bridged_can_address = ds->address();
  }
  return state;
}

void MainWindow::syncFromPlots(const PlotHostState &plots) {
  const std::string resolved_dbc = resolve_dbc_spec(plots.dbc);
  auto sync_dbc = [&]() {
    if (resolved_dbc.empty()) return;
    const auto files = dbc()->nonEmptyDBCFiles();
    const std::string cur_dbc = files.empty() ? std::string() : resolve_dbc_spec(files.front()->filename);
    if (resolved_dbc != cur_dbc) loadFile(resolved_dbc);
  };
  if (plots.stream) {
    auto *ds = dynamic_cast<DeviceStream *>(can);
    if (ds && (isLocalAddr(ds->address()) || ds->address() == plots.stream_address)) {
      sync_dbc();
      return;
    }
    ++load_gen_;
    loading_route_.clear();
    loading_data_dir_.clear();
    loading_seek_.reset();
    openStreamInternal(std::make_unique<DeviceStream>(), resolved_dbc, std::nullopt, !isLocalAddr(plots.stream_address));
    return;
  }
  std::string spec = util::strip(plots.route_name);
  if (spec.empty()) {
    sync_dbc();
    return;
  }
  if (spec.size() >= 2 && spec[spec.size() - 2] == '/') {
    const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(spec.back())));
    if (c == 'a' || c == 'r' || c == 'q') spec.resize(spec.size() - 2);
  }
  const auto parsed = Route::parseRoute(spec);
  std::error_code ec1, ec2;
  const auto canon_plots_dir = plots.data_dir.empty() ? std::filesystem::path() : std::filesystem::weakly_canonical(plots.data_dir, ec1);
  if (auto *rs = dynamic_cast<ReplayStream *>(can); rs && rs->getReplay()) {
    const std::string &rdir = rs->getReplay()->route().dir();
    const auto canon_rdir = rdir.empty() ? std::filesystem::path() : std::filesystem::weakly_canonical(rdir, ec2);
    const auto &cur = rs->getReplay()->route().identifier();
    if ((ec2 ? std::filesystem::path(rdir) : canon_rdir) == (ec1 ? std::filesystem::path(plots.data_dir) : canon_plots_dir) &&
        !parsed.str.empty() && cur.str == parsed.str && cur.begin_segment == parsed.begin_segment && cur.end_segment == parsed.end_segment) {
      seekStream(rs, plots.time, plots.mono_time, plots.paused);
      sync_dbc();
      return;
    }
  }
  const uint32_t flags = last_replay_flags_;
  const bool auto_src = last_auto_source_;
  startup_loader_ = [spec, data_dir = plots.data_dir, flags, auto_src]() -> std::unique_ptr<AbstractStream> {
    auto rs = std::make_unique<ReplayStream>();
    Connection err = rs->error.connect([](const std::string &msg) {
      utils::runOnMainThread([msg]() { MessageBox::warning("Error", msg); });
    });
    return rs->loadRoute(spec, data_dir, flags, auto_src) ? std::move(rs) : nullptr;
  };
  loadStartupStream(resolved_dbc, PendingPlotSeek{plots.time, plots.mono_time, plots.paused}, plots.route_name, plots.data_dir);
}

void MainWindow::saveFiles(bool as, std::function<void()> then) {
  const std::vector<DBCFile *> files = dbc()->nonEmptyDBCFiles();
  auto next = std::make_shared<std::function<void(size_t)>>();
  *next = [this, as, files, next, then](size_t i) {
    if (i >= files.size()) {
      if (then) then();
      return;
    }
    auto cb = [next, i]() { (*next)(i + 1); };
    as ? saveFileAs(files[i], cb) : saveFile(files[i], cb);
  };
  (*next)(0);
}

void MainWindow::save(std::function<void()> then) {
  saveFiles(false, std::move(then));
}

void MainWindow::saveAs(std::function<void()> then) {
  saveFiles(true, std::move(then));
}

void MainWindow::closeFile(SourceSet s, std::function<void()> then) {
  remindSaveChanges([s, then]() {
    if (s == SOURCE_ALL) {
      dbc()->closeAll();
    } else {
      dbc()->close(s);
    }
    if (then) then();
  });
}

void MainWindow::closeFile(DBCFile *dbc_file) {
  assert(dbc_file != nullptr);
  remindSaveChanges([this, dbc_file]() {
    dbc()->close(dbc_file);
    // Ensure we always have at least one file open
    if (dbc()->dbcCount() == 0) {
      newFile();
    }
  });
}

void MainWindow::saveFile(DBCFile *dbc_file, std::function<void()> then) {
  assert(dbc_file != nullptr);
  if (!dbc_file->filename.empty()) {
    dbc_file->save();
    UndoStack::instance()->setClean();
    showStatusMessage("File saved", 2000);
    if (then) then();
  } else if (!dbc_file->isEmpty()) {
    saveFileAs(dbc_file, then);
  } else if (then) {
    then();
  }
}

void MainWindow::saveFileAs(DBCFile *dbc_file, std::function<void()> then) {
  std::string title = "Save File (bus: " + toString(dbc()->sources(dbc_file)) + ")";
  std::string default_path = (std::filesystem::path(settings.last_dir) / "untitled.dbc").string();
  FileDialog::getSaveFileName(title, default_path, ".dbc", [this, dbc_file, then](const std::string &fn) {
    if (!fn.empty()) {
      dbc_file->saveAs(fn);
      UndoStack::instance()->setClean();
      showStatusMessage("File saved as " + fn, 2000);
      updateRecentFiles(fn);
    }
    if (then) then();
  });
}

void MainWindow::saveToClipboard() {
  // Should not be called with more than 1 file open
  for (auto dbc_file : dbc()->nonEmptyDBCFiles()) {
    saveFileToClipboard(dbc_file);
  }
}

void MainWindow::saveFileToClipboard(DBCFile *dbc_file) {
  assert(dbc_file != nullptr);
  copyToClipboard(dbc_file->generateDBC());
}

void MainWindow::copyToClipboard(const std::string &text) {
  if (utils::setClipboardText(text)) {
    MessageBox::information("Copy to Clipboard", "DBC copied successfully.");
  } else {
    MessageBox::warning("Copy to Clipboard", "Failed to copy DBC to clipboard. Install xclip (X11) or wl-clipboard (Wayland).");
  }
}

void MainWindow::drawManageDBCsMenu() {
  for (int source : can->sources) {
    if (source >= 64) continue; // Sent and blocked buses are handled implicitly

    SourceSet ss = {source, uint8_t(source + 128), uint8_t(source + 192)};

    auto dbc_file = dbc()->findDBCFile(source);
    const std::string title = "Bus " + std::to_string(source) + " (" + (dbc_file ? dbc_file->name() : "No DBCs loaded") + ")";
    ImGui::PushID(source);
    if (dropdown::BeginMenu(title.c_str())) {
      if (dropdown::Item("New DBC File")) newFile(ss);
      if (dropdown::Item("Open DBC File...")) openFile(ss);
      if (dropdown::Item("Load DBC from Clipboard")) loadFromClipboard(ss, false);

      // Show sub-menu for each dbc for this source.
      if (dbc_file) {
        ImGui::Separator();
        dropdown::Item((dbc_file->name() + " (" + toString(dbc()->sources(dbc_file)) + ")").c_str(), nullptr, false, false);
        if (dropdown::Item("Save...")) saveFile(dbc_file);
        if (dropdown::Item("Save As...")) saveFileAs(dbc_file);
        if (dropdown::Item("Copy to Clipboard")) saveFileToClipboard(dbc_file);
        if (dropdown::Item("Remove from This Bus...")) closeFile(ss, {});
        if (dropdown::Item("Remove from All Buses...")) closeFile(dbc_file);
      }
      dropdown::EndMenu();
    }
    ImGui::PopID();
  }
}

void MainWindow::updateRecentFiles(const std::string &fn) {
  settings.recent_files.erase(std::remove(settings.recent_files.begin(), settings.recent_files.end(), fn), settings.recent_files.end());
  settings.recent_files.insert(settings.recent_files.begin(), fn);
  while (settings.recent_files.size() > MAX_RECENT_FILES) {
    settings.recent_files.pop_back();
  }
  settings.last_dir = std::filesystem::absolute(fn).parent_path().string();
}

void MainWindow::drawRecentFilesMenu() {
  int num_recent_files = std::min<int>(settings.recent_files.size(), MAX_RECENT_FILES);
  if (!num_recent_files) {
    dropdown::Item("No Recent Files", nullptr, false, false);
    return;
  }

  for (int i = 0; i < num_recent_files; ++i) {
    std::string text = std::to_string(i + 1) + " " + std::filesystem::path(settings.recent_files[i]).filename().string();
    ImGui::PushID(i);
    if (dropdown::Item(text.c_str())) loadFile(settings.recent_files[i]);
    ImGui::PopID();
  }
}

void MainWindow::remindSaveChanges(std::function<void()> then) {
  if (UndoStack::instance()->isClean()) {
    UndoStack::instance()->clear();
    if (then) then();
    return;
  }
  std::string text = "You have unsaved changes. Select OK to save them or Cancel to discard them.";
  MessageBox::question("Unsaved Changes", text, [this, then](bool ok) {
    if (ok) {
      save([this, then]() { remindSaveChanges(then); });
    } else {
      UndoStack::instance()->clear();
      if (then) then();
    }
  });
}

void MainWindow::updateDownloadProgress(uint64_t cur, uint64_t total, bool success) {
  const double fraction = total > 0 ? cur / (double)total : 0.0;
  if (wait_dlg_.open) wait_dlg_.value = (int)(fraction * 100);
  if (success && cur < total) {
    status_bar_.progress_value = fraction;
    status_bar_.progress_text = "Downloading " + std::to_string((int)(fraction * 100)) + "% (" + formattedDataSize(total) + ")";
    status_bar_.progress_visible = true;
  } else {
    status_bar_.progress_visible = false;
  }
}

void MainWindow::close() {
  if (closing_) return;
  closing_ = true;
  remindSaveChanges([this]() { finishClose(); });
}

void MainWindow::finishClose() {
  // save states
  auto &state = inistate::main_window;
  if (!skip_save_geometry_) {
    state.maximized = glfwGetWindowAttrib(window_, GLFW_MAXIMIZED);
    if (full_screen_) {
#ifndef __APPLE__
      // macOS full screen is the native Cocoa toggle, keep the loaded geometry there
      state.pos[0] = windowed_rect_[0]; state.pos[1] = windowed_rect_[1];
      state.size[0] = windowed_rect_[2]; state.size[1] = windowed_rect_[3];
#endif
    } else if (!state.maximized) {
      glfwGetWindowPos(window_, &state.pos[0], &state.pos[1]);
      glfwGetWindowSize(window_, &state.size[0], &state.size[1]);
    }
    state.has_geometry = state.size[0] > 0 && state.size[1] > 0;
  }
  state.messages_visible = messages_visible_;
  state.video_visible = video_visible_;
  state.charts_visible = charts_visible_;
  settings.ui_state = inistate::save();

  saveSessionState();
  settings.save();
  exited_ = true;
}

void MainWindow::openSettings() {
  settings_dialog_.open();
}

void MainWindow::findSimilarBits() {
  auto dlg = std::make_unique<FindSimilarBitsDlg>();
  dlg->connections_.push_back(dlg->openMessage.connect([this](const MessageId &id) { messages_widget_->selectMessage(id); }));
  tool_dialogs_.push_back(std::move(dlg));
}

void MainWindow::findSignal() {
  auto dlg = std::make_unique<FindSignalDlg>();
  dlg->connections_.push_back(dlg->openMessage.connect([this](const MessageId &id) { messages_widget_->selectMessage(id); }));
  tool_dialogs_.push_back(std::move(dlg));
}

void MainWindow::toggleHelp() {
  help_overlay_.toggle();
}

void MainWindow::toggleFullScreen() {
#ifdef __APPLE__
  toggleNativeFullScreen(window_);
#else
  full_screen_ = !full_screen_;
  if (full_screen_) {
    glfwGetWindowPos(window_, &windowed_rect_[0], &windowed_rect_[1]);
    glfwGetWindowSize(window_, &windowed_rect_[2], &windowed_rect_[3]);
    GLFWmonitor *monitor = glfwGetPrimaryMonitor();
    const GLFWvidmode *mode = monitor != nullptr ? glfwGetVideoMode(monitor) : nullptr;
    if (mode == nullptr) {
      full_screen_ = false;
      return;
    }
    glfwSetWindowMonitor(window_, monitor, 0, 0, mode->width, mode->height, mode->refreshRate);
  } else {
    glfwSetWindowMonitor(window_, nullptr, windowed_rect_[0], windowed_rect_[1], windowed_rect_[2], windowed_rect_[3], 0);
    glfwMaximizeWindow(window_);
  }
#endif
}

void MainWindow::saveSessionState() {
  settings.recent_dbc_file = "";
  settings.active_msg_id = "";
  settings.selected_msg_ids.clear();
  settings.active_charts.clear();

  const auto files = dbc()->nonEmptyDBCFiles();
  if (!files.empty()) settings.recent_dbc_file = files.front()->filename;

  if (auto *detail = center_widget_.getDetailWidget()) {
    auto [active_id, ids] = detail->serializeMessageIds();
    settings.active_msg_id = active_id;
    settings.selected_msg_ids = ids;
  }
  if (charts_widget_) {
    settings.active_charts = charts_widget_->serializeChartIds();
  }
}

void MainWindow::restoreSessionState() {
  if (settings.recent_dbc_file.empty() || dbc()->nonEmptyDBCCount() == 0) return;

  if (dbc()->nonEmptyDBCFiles().front()->filename != settings.recent_dbc_file) return;

  if (!settings.selected_msg_ids.empty()) {
    center_widget_.ensureDetailWidget()->restoreTabs(settings.active_msg_id, settings.selected_msg_ids);
  }

  if (charts_widget_ != nullptr && !settings.active_charts.empty()) {
    charts_widget_->restoreChartsFromIds(settings.active_charts);
  }
}

void MainWindow::handleShortcuts() {
  const ImGuiIO &io = ImGui::GetIO();
  for (const KeyEvent &e : takeKeyEvents()) {
    const bool ctrl = e.mods & (GLFW_MOD_CONTROL | GLFW_MOD_SUPER);
    const bool shift = e.mods & GLFW_MOD_SHIFT;
    // a focused text input consumes Space but not the Ctrl/F-key sequences
    if (e.key == GLFW_KEY_SPACE && !ctrl && can && !io.WantTextInput) can->pause(!can->isPaused());
    if (e.key == GLFW_KEY_F1) toggleHelp();
    if (e.key == GLFW_KEY_F11 && ctrl) toggleFullScreen();
    // an open popup or a focused text input takes Esc first
    if (e.key == GLFW_KEY_ESCAPE && full_screen_ && !io.WantTextInput &&
        !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel)) {
      toggleFullScreen();
    }
    if (!ctrl) continue;
    if (e.key == GLFW_KEY_N) newFile();
    if (e.key == GLFW_KEY_O) openFile();
    if (e.key == GLFW_KEY_S) {
      if (shift) {
        if (dbc()->nonEmptyDBCCount() == 1) saveAs();
      } else if (dbc()->nonEmptyDBCCount() > 0) {
        save();
      }
    }
    // a focused text input swallows Ctrl+Z / Ctrl+Shift+Z
    if (e.key == GLFW_KEY_Z && !io.WantTextInput) shift ? UndoStack::instance()->redo() : UndoStack::instance()->undo();
    if (e.key == GLFW_KEY_Q) close();
  }
}

void MainWindow::drawStatusBar() {
  ImGui::PushStyleColor(ImGuiCol_ChildBg, ImGui::GetStyle().Colors[ImGuiCol_MenuBarBg]);
  ImGui::BeginChild("status_bar", ImVec2(0, ImGui::GetFrameHeight()), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
  const ImVec2 min = ImGui::GetWindowPos();
  ImGui::GetWindowDrawList()->AddRectFilled(min, ImVec2(min.x + ImGui::GetWindowWidth(), min.y + 1.0f), ImGui::GetColorU32(ImGuiCol_Border));
  // a borderless child gets no WindowPadding, so both ends sit flush against the edge and clip. Inset by
  // WindowPadding.x, which lines the text up with the content of the docked panels above (the messages table).
  const float width = ImGui::GetContentRegionAvail().x;
  const float pad = ImGui::GetStyle().WindowPadding.x;
  pushMonoFont(ImGui::GetStyle().FontSizeBase);
  const float fps_x = std::max(pad, width - pad - ImGui::CalcTextSize("999 FPS").x);
  popMonoFont();
  const float progress_width = std::min(300.0f, std::max(0.0f, fps_x - pad - 20.0f));
  const float progress_x = fps_x - progress_width - 10.0f;
  const float message_end = status_bar_.progress_visible ? progress_x - ImGui::GetStyle().ItemSpacing.x : fps_x - 10.0f;
  ImGui::PushClipRect(min, ImVec2(min.x + std::max(pad, message_end), min.y + ImGui::GetWindowHeight()), true);
  ImGui::SetCursorPosX(pad);
  ImGui::AlignTextToFramePadding();
  const float text_y = ImGui::GetCursorPosY();
  // a temporary message hides the normal widgets, permanent widgets stay on the right
  auto &bar = status_bar_;
  if (!bar.message.empty() && (bar.message_until == 0 || ImGui::GetTime() < bar.message_until)) {
    ImGui::TextUnformatted(bar.message.c_str());
  } else {
    bar.message.clear();
    ImGui::TextUnformatted("For help, press F1");
  }
  ImGui::PopClipRect();
  if (bar.progress_visible && progress_width > 0) {
    const float progress_height = 16.0f;
    ImGui::PushFont(ImGui::GetFont(), 12.0f);
    const std::string percentage = std::to_string((int)(bar.progress_value * 100)) + "%";
    const char *label = bar.progress_text.c_str();
    const float text_width = progress_width - 2 * ImGui::GetStyle().FramePadding.x;
    if (ImGui::CalcTextSize(label).x > text_width) label = percentage.c_str();
    if (ImGui::CalcTextSize(label).x > text_width) label = "";
    ImGui::SameLine(progress_x);
    ImGui::SetCursorPosY((ImGui::GetWindowHeight() - progress_height) / 2.0f);
    ImGui::ProgressBar(bar.progress_value, ImVec2(progress_width, progress_height), label);
    ImGui::PopFont();
    ImGui::SetItemTooltip("%s", bar.progress_text.c_str());
  }
  ImGui::SameLine(fps_x);
  ImGui::SetCursorPosY(text_y);
  pushMonoFont(ImGui::GetStyle().FontSizeBase);
  ImGui::Text("%3.0f FPS", ImGui::GetIO().Framerate);
  popMonoFont();
  ImGui::SetItemTooltip("UI rendering rate (frames per second)");
  ImGui::EndChild();
  ImGui::PopStyleColor();
}

void MainWindow::drawWaitDialog() {
  const char *id = "###WaitDialog";
  if (wait_dlg_.open && !ImGui::IsPopupOpen(id) && ImGui::GetTime() >= wait_dlg_.show_at) ImGui::OpenPopup(id);
  if (!ImGui::IsPopupOpen(id)) return;  // keep submitting until CloseCurrentPopup ran, a stale modal blocks all input
  ImGui::SetNextWindowSize(ImVec2(400.0f, 0.0f), ImGuiCond_Always);
  setNextDialogWindow(ImVec2(0.0f, 0.0f));
  if (ImGui::BeginPopupModal(id, nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_AlwaysAutoResize)) {
    ImGui::TextUnformatted(wait_dlg_.text.c_str());
    // no text until the progress is set
    ImGui::ProgressBar(wait_dlg_.value / 100.0f, ImVec2(-1.0f, 0.0f), wait_dlg_.value == 0 ? "" : (const char *)nullptr);
    bool abort = false, rejected = false;
    dialogButtons("Abort", &abort, &rejected, true, nullptr);
    if (abort || rejected) {
      wait_dlg_.open = false;
      close();
    }
    if (!wait_dlg_.open) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
  }
}

void MainWindow::drawDockspace() {
  const ImGuiViewport *viewport = ImGui::GetMainViewport();
  // Use the menu bar's current-frame reservation, including on the first frame.
  const ImRect work_rect = static_cast<const ImGuiViewportP *>(viewport)->GetBuildWorkRect();
  ImGui::SetNextWindowPos(work_rect.Min);
  ImGui::SetNextWindowSize(work_rect.GetSize());
  ImGui::SetNextWindowViewport(viewport->ID);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
  const ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
                                 ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus |
                                 ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoBackground |
                                 ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
  ImGui::Begin("##host", nullptr, flags);
  ImGui::PopStyleVar(3);

  // the status bar sits below the dockspace: reserve its height plus the item spacing between the two,
  // otherwise the host window is a few pixels taller than the viewport and scrolls
  const float status_height = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.y;
  const ImVec2 dock_size(ImGui::GetContentRegionAvail().x, ImGui::GetContentRegionAvail().y - status_height);
  const ImGuiID dock_id = ImGui::GetID("cabana_dockspace");
  if (reset_layout_ || ImGui::DockBuilderGetNode(dock_id) == nullptr ||
      (!ImGui::FindWindowByName(CHARTS_WINDOW) && !ImGui::FindWindowSettingsByID(ImHashStr(CHARTS_WINDOW)))) {
    // Messages left, route above charts on the right, details in the middle.
    ImGui::DockBuilderRemoveNode(dock_id);
    ImGui::DockBuilderAddNode(dock_id, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodePos(dock_id, ImGui::GetCursorScreenPos());
    ImGui::DockBuilderSetNodeSize(dock_id, dock_size);
    ImGuiID center = dock_id, left = 0, right = 0, charts = 0;
    ImGui::DockBuilderSplitNode(center, ImGuiDir_Left, 0.28f, &left, &center);
    ImGui::DockBuilderSplitNode(center, ImGuiDir_Right, 0.4f, &right, &center);
    ImGui::DockBuilderSplitNode(right, ImGuiDir_Down, 0.55f, &charts, &right);
    ImGui::DockBuilderDockWindow(CHARTS_WINDOW, charts);
    ImGui::DockBuilderDockWindow(MESSAGES_PANEL_ID, left);
    ImGui::DockBuilderDockWindow(VIDEO_PANEL, right);
    ImGui::DockBuilderDockWindow(CENTER_PANEL, center);
    ImGui::DockBuilderFinish(dock_id);
    reset_layout_ = false;
  }
  // a panel never shrinks past half the width where the signal view's tool bar squishes
  const float min_panel_width = (SignalView::minimumWidth() + (ImGui::GetStyle().WindowPadding.x + ImGui::GetStyle().WindowBorderSize) * 2) * 0.5f;
  ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, ImVec2(min_panel_width, ImGui::GetStyle().WindowMinSize.y));
  ImGui::DockSpace(dock_id, dock_size);
  ImGui::PopStyleVar();
  drawStatusBar();
  ImGui::End();
}

namespace {
// closing a panel that floated out into its own os window brings it back into the default layout, only
// the close button of a docked panel hides it
bool floatingOut() { return ImGui::GetWindowViewport() != ImGui::GetMainViewport(); }

// the side panels float out like the dialogs, and their dock nodes have no window menu button: its
// only entry hides the tab bar, and with it the title and the close button
void setNextPanelClass() {
  ImGuiWindowClass window_class;
  window_class.ViewportFlagsOverrideSet = ImGuiViewportFlags_NoAutoMerge;
  window_class.DockNodeFlagsOverrideSet = ImGuiDockNodeFlags_NoWindowMenuButton;
  ImGui::SetNextWindowClass(&window_class);
}

bool beginPanel(const char *name, bool *open, ImGuiWindowFlags flags = 0) {
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
  const bool visible = ImGui::Begin(name, open, flags | ImGuiWindowFlags_NoCollapse);
  ImGui::PopStyleVar();
  return visible;
}
}  // namespace

void MainWindow::drawMessagesPanel() {
  const std::string name = (messages_widget_ ? messages_widget_->title() : "MESSAGES") + std::string(MESSAGES_PANEL_ID);
  setNextPanelClass();
  if (beginPanel(name.c_str(), &messages_visible_)) {
    if (messages_widget_) {
      help_overlay_.add(messages_widget_->whatsThis(), ImGui::GetCurrentWindow()->Rect());
      messages_widget_->draw();
    }
  }
  const bool floating = floatingOut();
  ImGui::End();
  if (!messages_visible_ && floating) messages_visible_ = reset_layout_ = true;
}

void MainWindow::drawVideoPanel() {
  const std::string name = std::string(videoPanelTitle()) + VIDEO_PANEL;
  setNextPanelClass();
  const bool video_open = beginPanel(name.c_str(), &video_visible_);
  const bool floating = floatingOut();
  if (video_widget_ && !video_open) {
    video_widget_->setVisible(false);  // the dock is collapsed or tabbed behind another one, like hideEvent
  } else if (video_widget_) {
    help_overlay_.add(video_widget_->whatsThis(), ImGui::GetCurrentWindow()->Rect());
    video_widget_->draw();
  }
  ImGui::End();
  if (!video_visible_ && floating) video_visible_ = reset_layout_ = true;
}

void MainWindow::draw() {
#ifdef __APPLE__
  full_screen_ = isNativeFullScreen(window_);
#endif
  auto pending = std::move(next_frame_);
  next_frame_.clear();
  for (auto &fn : pending) fn();

  if (ImGui::GetTopMostPopupModal() == nullptr) {
    handleShortcuts();
  } else {
    takeKeyEvents();  // modal dialogs swallow the shortcuts
  }
  if (!full_screen_) drawMenuBar();
  drawDockspace();

  // the central widget has no scrollbars of its own (the views inside scroll)
  setNextPanelClass();
  if (beginPanel(CENTER_PANEL, nullptr, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
    center_widget_.draw();
    if (auto *detail = center_widget_.getDetailWidget(); detail && help_overlay_.visible()) {
      for (const auto &[text, rect] : detail->helpRects()) help_overlay_.add(text, rect);
    }
  }
  ImGui::End();
  // Submit the same dock windows while loading, so ImGui doesn't collapse their
  // nodes and then redistribute the layout when the stream's widgets arrive.
  if (messages_visible_) drawMessagesPanel();
  if (video_widget_ && !video_visible_) video_widget_->setVisible(false);
  if (video_visible_) drawVideoPanel();
  if (charts_visible_) {
    const std::string charts_title = "Charts: " + std::to_string(charts_widget_ ? charts_widget_->chartCount() : 0) + "###ChartsWindow";
    setNextPanelClass();
    if (beginPanel(charts_title.c_str(), &charts_visible_, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
      if (charts_widget_) {
        help_overlay_.add(charts_widget_->whatsThis(), ImGui::GetCurrentWindow()->Rect());
        charts_widget_->draw();
      }
    }
    ImGui::End();
  }
  for (auto it = tool_dialogs_.begin(); it != tool_dialogs_.end();) {
    it = (*it)->draw() ? it + 1 : tool_dialogs_.erase(it);
  }

  stream_selector_.draw();
  settings_dialog_.draw();
  drawWaitDialog();
  FileDialog::draw();
  MessageBox::draw();
  help_overlay_.draw();

  // Escape closes the top-most non-modal popup (a menu or a combo list) on its own; the modal dialogs
  // handled Escape themselves above when they were on top
  if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
    ImGuiWindow *top = topPopupWindow();
    if (top != nullptr && !(top->Flags & ImGuiWindowFlags_Modal)) ImGui::ClosePopupToLevel(GImGui->OpenPopupStack.Size - 1, true);
  }
}
