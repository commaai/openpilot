#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

#include "tools/jotpluggler/app.h"
#include "tools/jotpluggler/cli.h"
#include "tools/jotpluggler/internal.h"

namespace {

constexpr const char *DEMO_ROUTE = "5beb9b58bd12b691/0000010a--a51155e496";

void print_usage(const char *argv0, bool cabana) {
  std::cerr
      << "Usage: " << (cabana ? std::string(argv0) + " --plots" : std::string(argv0)) << " [--layout <layout>] [options] [route]\n"
      << "\n"
      << "Options:\n"
      << "  --layout <layout>  JSON layout or PlotJuggler XML layout\n"
      << "  --demo\n"
      << "  --data-dir <dir> (alias: --data_dir)\n"
      << "  --dbc <name|path>\n"
      << "  --can\n"
      << "  --check-layout\n"
      << "  --time <seconds>\n"
      << "  --stream\n"
      << "  --address <host>\n"
      << "  --buffer-seconds <seconds>\n"
      << "  --width <pixels>\n"
      << "  --height <pixels>\n"
      << "  --output <png>\n"
      << "  --show\n"
      << "  --sync-load\n"
      << "  --no-migration\n"
      << "\n"
      << "Examples:\n"
      << "  " << argv0 << "\n"
      << "  " << argv0 << " --demo\n"
      << "  " << argv0 << " --layout longitudinal --demo\n"
      << "  " << argv0 << " --layout longitudinal --demo --output /tmp/longitudinal.png\n"
      << "  " << argv0 << " --stream --show\n"
      << "  " << argv0 << " --stream --address 192.168.60.52 --buffer-seconds 45 --show\n";
}

bool parse_int(const char *value, int *out) {
  if (value == nullptr || *value == '\0') return false;
  errno = 0;
  char *end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0' || errno == ERANGE ||
      parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max()) return false;
  *out = static_cast<int>(parsed);
  return true;
}

bool parse_double(const char *value, double *out) {
  if (value == nullptr || *value == '\0') return false;
  errno = 0;
  char *end = nullptr;
  const double parsed = std::strtod(value, &end);
  if (end == value || *end != '\0' || errno == ERANGE || !std::isfinite(parsed)) return false;
  *out = parsed;
  return true;
}

std::optional<int> parse_plotter_options(int argc, char *argv[], bool cabana, Options *out,
                                         bool *width_set = nullptr, bool *height_set = nullptr) {
  Options &options = *out;
  options.cabana = cabana;
  bool missing = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto require_value = [&](const char *flag) -> const char * {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << flag << "\n";
        print_usage(argv[0], cabana);
        missing = true;
        return "";
      }
      return argv[++i];
    };

    if (arg == "--layout") {
      options.layout = require_value("--layout");
    } else if (arg.rfind("--layout=", 0) == 0) {
      options.layout = arg.substr(9);
    } else if (arg == "--demo") {
      if (!options.route_name.empty()) { std::cerr << "Multiple routes specified\n"; return 2; }
      options.route_name = DEMO_ROUTE;
    } else if (arg == "--data-dir" || arg == "--data_dir") {
      options.data_dir = require_value(arg.c_str());
    } else if (arg == "--dbc") {
      options.dbc = require_value("--dbc");
    } else if (arg == "--can") {
      // CAN decoding runs automatically when a DBC is available.
    } else if (arg == "--check-layout") {
      options.check_layout = true;
    } else if (arg == "--time") {
      double sec = 0.0;
      if (!parse_double(require_value("--time"), &sec) || sec < 0.0) {
        if (!missing) std::cerr << "Invalid time\n";
        return 2;
      }
      options.start_time = sec;
    } else if (arg == "--stream") {
      options.stream = true;
    } else if (arg == "--address") {
      options.stream_address = require_value("--address");
    } else if (arg == "--buffer-seconds") {
      if (!parse_double(require_value("--buffer-seconds"), &options.stream_buffer_seconds)) {
        if (!missing) std::cerr << "Invalid buffer seconds\n";
        return 2;
      }
    } else if (arg == "--output") {
      options.output_path = require_value("--output");
    } else if (arg == "--width") {
      if (!parse_int(require_value("--width"), &options.width)) {
        if (!missing) std::cerr << "Invalid width\n";
        return 2;
      }
      if (width_set != nullptr) *width_set = true;
    } else if (arg == "--height") {
      if (!parse_int(require_value("--height"), &options.height)) {
        if (!missing) std::cerr << "Invalid height\n";
        return 2;
      }
      if (height_set != nullptr) *height_set = true;
    } else if (arg == "--show") {
      options.show = true;
    } else if (arg == "--sync-load") {
      options.sync_load = true;
    } else if (arg == "--no-migration") {
      options.migrate = false;
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0], cabana);
      return 0;
    } else if (!arg.empty() && arg[0] != '-' && options.route_name.empty()) {
      options.route_name = arg;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      print_usage(argv[0], cabana);
      return 2;
    }
    if (missing) return 2;
  }

  if (options.output_path.empty() && !options.show && !options.check_layout) options.show = true;
  if (options.width <= 0 || options.height <= 0) {
    std::cerr << "Width and height must be positive\n";
    return 2;
  }
  if (options.stream && !options.route_name.empty()) {
    std::cerr << "Route/file mode and --stream are mutually exclusive\n";
    return 2;
  }
  if (options.check_layout && (options.layout.empty() || options.stream)) {
    std::cerr << "--check-layout requires --layout and cannot be used with --stream\n";
    return 2;
  }
  if (!std::isfinite(options.stream_buffer_seconds) || options.stream_buffer_seconds <= 0.0) {
    std::cerr << "Buffer seconds must be positive\n";
    return 2;
  }
  if (!options.dbc.empty() && !load_dbc_by_name(options.dbc).has_value()) {
    std::cerr << "DBC not found: " << options.dbc << "\n";
    return 2;
  }
  return std::nullopt;
}

}  // namespace

std::optional<int> parse_plotter_args(int argc, char *argv[], bool cabana, PlotHostState *out_state) {
  Options o;
  bool width_set = false, height_set = false;
  if (auto code = parse_plotter_options(argc, argv, cabana, &o, &width_set, &height_set)) return code;
  if (o.check_layout || !o.output_path.empty()) return run(o);
  if (!o.layout.empty()) {
    try {
      load_sketch_layout(resolve_layout_path(o.layout), cabana);
    } catch (const std::exception &err) {
      std::cerr << err.what() << "\n";
      return 1;
    }
  }
  *out_state = PlotHostState{
    .layout = o.layout,
    .route_name = o.route_name,
    .data_dir = o.data_dir,
    .dbc = o.dbc,
    .stream = o.stream,
    .migrate = o.migrate,
    .sync_load = o.sync_load,
    .stream_address = o.stream_address,
    .stream_buffer_seconds = o.stream_buffer_seconds,
    .time = o.start_time,
    .width = width_set ? o.width : 0,
    .height = height_set ? o.height : 0,
  };
  return std::nullopt;
}

int run_plotter(int argc, char *argv[], bool cabana) {
  Options o;
  if (auto code = parse_plotter_options(argc, argv, cabana, &o)) return *code;
  return run(o);
}
