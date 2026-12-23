#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

#include "tools/jotpluggler/app.h"
#include "tools/jotpluggler/cli.h"

namespace {

constexpr const char *DEMO_ROUTE = "5beb9b58bd12b691/0000010a--a51155e496";

void print_usage(const char *argv0) {
  std::cerr
      << "Usage: " << argv0 << " [--layout <layout>] [options] [route]\n"
      << "\n"
      << "Options:\n"
      << "  --demo\n"
      << "  --data-dir <dir>\n"
      << "  --stream\n"
      << "  --dbc <name>          override automatic CAN decoding\n"
      << "  --can                 accepted for compatibility, CAN is included by default\n"
      << "  --check-layout        load a layout and report coverage without opening a window\n"
      << "  --time <seconds>      initial replay cursor\n"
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
  char *end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0') return false;
  if (parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max()) return false;
  *out = static_cast<int>(parsed);
  return true;
}

bool parse_double(const char *value, double *out) {
  char *end = nullptr;
  const double parsed = std::strtod(value, &end);
  if (end == value || *end != '\0') return false;
  if (!std::isfinite(parsed)) return false;
  *out = parsed;
  return true;
}

}  // namespace

int run_plotter(int argc, char *argv[], bool cabana) {
  Options options;
  options.cabana = cabana;
  const std::string usage = cabana ? "cabana --plots" : argv[0];
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto require_value = [&](const char *flag) -> const char * {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << flag << "\n";
        print_usage(usage.c_str());
        std::exit(2);
      }
      return argv[++i];
    };

    if (arg == "--layout") {
      options.layout = require_value("--layout");
    } else if (arg.rfind("--layout=", 0) == 0 && arg.size() > 9) {
      options.layout = arg.substr(9);
    } else if (arg == "--check-layout") {
      options.check_layout = true;
    } else if (arg == "--can") {
      // CAN decoding is automatic in the plot workspace.
    } else if (arg == "--dbc") {
      options.dbc = require_value("--dbc");
      if (options.dbc.empty() || !load_dbc_by_name(options.dbc)) {
        std::cerr << "Unknown DBC: " << options.dbc << "\n";
        return 2;
      }
    } else if (arg == "--time") {
      double time = 0;
      if (!parse_double(require_value("--time"), &time) || time < 0) {
        std::cerr << "Invalid replay time\n";
        return 2;
      }
      options.start_time = time;
    } else if (arg == "--demo") {
      if (!options.route_name.empty()) {
        std::cerr << "Specify only one route\n";
        return 2;
      }
      options.route_name = DEMO_ROUTE;
    } else if (arg == "--data-dir" || arg == "--data_dir") {
      options.data_dir = require_value("--data-dir");
    } else if (arg == "--stream") {
      options.stream = true;
    } else if (arg == "--address") {
      options.stream_address = require_value("--address");
    } else if (arg == "--buffer-seconds") {
      if (!parse_double(require_value("--buffer-seconds"), &options.stream_buffer_seconds)) {
        std::cerr << "Invalid buffer seconds\n";
        return 2;
      }
    } else if (arg == "--output") {
      options.output_path = require_value("--output");
    } else if (arg == "--width") {
      if (!parse_int(require_value("--width"), &options.width)) {
        std::cerr << "Invalid width\n";
        return 2;
      }
    } else if (arg == "--height") {
      if (!parse_int(require_value("--height"), &options.height)) {
        std::cerr << "Invalid height\n";
        return 2;
      }
    } else if (arg == "--show") {
      options.show = true;
    } else if (arg == "--sync-load") {
      options.sync_load = true;
    } else if (arg == "--no-migration") {
      options.migrate = false;
    } else if (arg == "--help" || arg == "-h") {
      print_usage(usage.c_str());
      return 0;
    } else if (!arg.empty() && arg[0] != '-' && options.route_name.empty()) {
      options.route_name = arg;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      print_usage(usage.c_str());
      return 2;
    }
  }

  if (options.check_layout && (options.layout.empty() || options.stream || options.show || !options.output_path.empty())) {
    std::cerr << "--check-layout requires a layout and cannot be combined with streaming or rendering\n";
    return 2;
  }
  if (options.output_path.empty() && !options.show && !options.check_layout) {
    options.show = true;
  }
  if (options.width <= 0 || options.height <= 0) {
    std::cerr << "Width and height must be positive\n";
    return 2;
  }
  if (options.stream && !options.route_name.empty()) {
    std::cerr << "Route/file mode and --stream are mutually exclusive\n";
    return 2;
  }
  if (options.stream_buffer_seconds <= 0.0) {
    std::cerr << "Buffer seconds must be positive\n";
    return 2;
  }

  return run(options);
}
