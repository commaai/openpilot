#include "system/camerad/cameras/camera_common.h"
#include "system/camerad/cameras/gpu_isp.h"
#include "system/camerad/cameras/nv12_info.h"

#include <arm_neon.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/media.h>
#include <linux/v4l2-mediabus.h>
#include <linux/v4l2-subdev.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "common/params.h"
#include "common/swaglog.h"
#include "common/timing.h"
#include "common/util.h"
#include "openpilot/cereal/gen/cpp/log.capnp.h"
#include "openpilot/cereal/messaging/messaging.h"
#include "openpilot/cereal/visionstream.h"
#include "msgq/visionipc/visionipc_server.h"

namespace {

ExitHandler do_exit;

const bool env_debug_frames = getenv("DEBUG_FRAMES") != nullptr;
const bool env_ctrl_exp_from_params = getenv("CTRL_EXP_FROM_PARAMS") != nullptr;

constexpr int NUM_CAMERAS = 3;
constexpr int V4L_BUF_COUNT = 4;
constexpr int ANALOG_GAIN_MAX_CNT = 55;

// VFE 170 PIX subdev controls exposed by mainline qcom-camss patch 0012.
constexpr uint32_t V4L2_CID_QCOM_VFE170_ISP_PRESET = V4L2_CID_USER_BASE + 0x1250;
constexpr uint32_t V4L2_CID_QCOM_VFE170_LSC = V4L2_CID_USER_BASE + 0x1251;

enum class CamssMode { AUTO, PIX, GPU, CPU };
enum class ActivePipeline { HW_PIX, GPU_ISP, CPU_NEON };

static const char *pipeline_name(ActivePipeline p) {
  switch (p) {
    case ActivePipeline::HW_PIX: return "HW_PIX";
    case ActivePipeline::GPU_ISP: return "GPU_ISP";
    case ActivePipeline::CPU_NEON: return "CPU_NEON";
  }
  return "UNKNOWN";
}

static CamssMode parse_camss_mode() {
  const char *env = getenv("CAMSS_MODE");
  if (!env || env[0] == '\0') {
    const char *force_cpu = getenv("CAMSS_FORCE_CPU");
    if (force_cpu && std::strcmp(force_cpu, "1") == 0) {
      return CamssMode::CPU;
    }
    return CamssMode::AUTO;
  }
  std::string s(env);
  for (char &ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (s == "pix") return CamssMode::PIX;
  if (s == "gpu") return CamssMode::GPU;
  if (s == "cpu") return CamssMode::CPU;
  if (s == "auto") return CamssMode::AUTO;
  LOGW("unknown CAMSS_MODE='%s', defaulting to auto", env);
  return CamssMode::AUTO;
}

static void reset_fd(unique_fd &uf, int new_fd = -1) {
  if (uf.fd_ >= 0) close(uf.fd_);
  uf.fd_ = new_fd;
}

static inline void write_frame_id_fast(VisionBuf *buf, uint64_t fid) {
  buf->set_frame_id(fid);
#if defined(__aarch64__)
  // Clean only the single cacheline holding the trailing frame_id word (~15 ns vs full DMA_BUF_SYNC).
  const uintptr_t addr = reinterpret_cast<uintptr_t>(buf->frame_id);
  asm volatile("dc cvac, %0\n\tdsb ish\n\t" :: "r"(addr) : "memory");
#else
  std::atomic_thread_fence(std::memory_order_release);
#endif
}

const float kAnalogGains[ANALOG_GAIN_MAX_CNT] = {
    1.0f, 1.0625f, 1.125f, 1.1875f, 1.25f, 1.3125f, 1.375f, 1.4375f, 1.5f, 1.5625f, 1.6875f,
    1.8125f, 1.9375f, 2.0f, 2.125f, 2.25f, 2.375f, 2.5f, 2.625f, 2.75f, 2.875f, 3.0f,
    3.125f, 3.375f, 3.625f, 3.875f, 4.0f, 4.25f, 4.5f, 4.75f, 5.0f, 5.25f, 5.5f,
    5.75f, 6.0f, 6.25f, 6.5f, 7.0f, 7.5f, 8.0f, 8.5f, 9.0f, 9.5f, 10.0f,
    10.5f, 11.0f, 11.5f, 12.0f, 12.5f, 13.0f, 13.5f, 14.0f, 14.5f, 15.0f, 15.5f};

const int32_t kOs04c10GainRegs[ANALOG_GAIN_MAX_CNT] = {
    0x080, 0x088, 0x090, 0x098, 0x0A0, 0x0A8, 0x0B0, 0x0B8, 0x0C0, 0x0C8, 0x0D8,
    0x0E8, 0x0F8, 0x100, 0x110, 0x120, 0x130, 0x140, 0x150, 0x160, 0x170, 0x180,
    0x190, 0x1B0, 0x1D0, 0x1F0, 0x200, 0x220, 0x240, 0x260, 0x280, 0x2A0, 0x2C0,
    0x2E0, 0x300, 0x320, 0x340, 0x380, 0x3C0, 0x400, 0x440, 0x480, 0x4C0, 0x500,
    0x540, 0x580, 0x5C0, 0x600, 0x640, 0x680, 0x6C0, 0x700, 0x740, 0x780, 0x7C0};

const int32_t kOx03c10GainRegs[ANALOG_GAIN_MAX_CNT] = {
    0x100, 0x110, 0x120, 0x130, 0x140, 0x150, 0x160, 0x170, 0x180, 0x190, 0x1B0,
    0x1D0, 0x1F0, 0x200, 0x220, 0x240, 0x260, 0x280, 0x2A0, 0x2C0, 0x2E0, 0x300,
    0x320, 0x360, 0x3A0, 0x3E0, 0x400, 0x440, 0x480, 0x4C0, 0x500, 0x540, 0x580,
    0x5C0, 0x600, 0x640, 0x680, 0x700, 0x780, 0x800, 0x880, 0x900, 0x980, 0xA00,
    0xA80, 0xB00, 0xB80, 0xC00, 0xC80, 0xD00, 0xD80, 0xE00, 0xE80, 0xF00, 0xF80};

struct CamssCameraConfig {
  int camera_num;
  int worker_core;
  VisionStreamType stream_type;
  float focal_len;
  const char *publish_name;
  cereal::FrameData::Builder (cereal::Event::Builder::*init_camera_state)();
  bool enabled;
  bool vignetting_correction;
  bool staggered_sof;
};

struct CamssSensorSpec {
  cereal::FrameData::ImageSensor image_sensor = cereal::FrameData::ImageSensor::UNKNOWN;
  bool is_os04c10 = true;
  float pixel_size_mm = 0.002f;
  uint32_t raw_width = 2688;
  uint32_t raw_height = 1520;
  uint32_t active_height = 1520;
  uint32_t frame_offset = 0;
  int out_scale = 2;
  uint32_t mbus_code = MEDIA_BUS_FMT_SBGGR12_1X12;
  uint32_t pix_fmt = V4L2_PIX_FMT_SBGGR12P;
  uint64_t readout_time_ns = 11000000ULL;

  float ev_scale = 150.0f;
  float dc_gain_factor = 1.0f;
  int dc_gain_min_weight = 1;
  int dc_gain_max_weight = 1;
  float dc_gain_on_grey = 0.9f;
  float dc_gain_off_grey = 1.0f;
  int exposure_time_min = 2;
  int exposure_time_max = 2352;
  int analog_gain_min_idx = 0;
  int analog_gain_rec_idx = 0;
  int analog_gain_max_idx = 0x28;
  int analog_gain_cost_delta = -1;
  float analog_gain_cost_low = 0.4f;
  float analog_gain_cost_high = 6.4f;
  float target_grey_factor = 0.01f;
  float min_ev = 2.0f;
  float max_ev = 2352.0f * 8.5f;
  const int32_t *gain_regs = kOs04c10GainRegs;

  int16_t black_level = 48;
  int16_t ccm_rgb[9] = {};
  uint8_t gamma_lut[4096] = {};
  uint8_t gamma64_base[64] = {};
  uint8_t gamma64_diff[64] = {};
  uint16_t lin_lut[4096] = {};
};

static int16_t sign_extend_12(uint32_t v) {
  v &= 0xfffu;
  return (v & 0x800u) ? static_cast<int16_t>(v | 0xf000u) : static_cast<int16_t>(v);
}

static CamssSensorSpec make_sensor_spec(bool is_os04c10) {
  CamssSensorSpec s;
  s.is_os04c10 = is_os04c10;

  if (is_os04c10) {
    s.image_sensor = cereal::FrameData::ImageSensor::OS04C10;
    s.pixel_size_mm = 0.002f;
    s.raw_width = 2688;
    s.raw_height = 1520;
    s.active_height = 1520;
    s.frame_offset = 0;
    s.out_scale = 2;
    s.mbus_code = MEDIA_BUS_FMT_SBGGR12_1X12;
    s.pix_fmt = V4L2_PIX_FMT_SBGGR12P;
    s.readout_time_ns = 11000000ULL;
    s.ev_scale = 150.0f;
    s.dc_gain_factor = 1.0f;
    s.exposure_time_min = 2;
    s.exposure_time_max = 2352;
    s.analog_gain_max_idx = 0x28;
    s.gain_regs = kOs04c10GainRegs;
    s.min_ev = s.exposure_time_min * kAnalogGains[s.analog_gain_min_idx];
    s.max_ev = s.exposure_time_max * s.dc_gain_factor * kAnalogGains[s.analog_gain_max_idx];
    s.black_level = 48;

    const uint32_t gbr[9] = {
      0x0c2, 0xfe0, 0xfde,
      0xfa7, 0x0d9, 0x000,
      0xfca, 0xfef, 0x0c7,
    };
    const int map[3] = {2, 0, 1};
    for (int r = 0; r < 3; r++) {
      for (int c = 0; c < 3; c++) {
        s.ccm_rgb[r * 3 + c] = sign_extend_12(gbr[map[r] * 3 + map[c]]);
      }
    }
    for (int i = 0; i < 4096; i++) {
      float fx = i / 4095.0f;
      float fy = (10.0f * fx) / (1.0f + 9.0f * fx);
      s.gamma_lut[i] = static_cast<uint8_t>(std::clamp(int(fy * 255.0f + 0.5f), 0, 255));
      s.lin_lut[i] = static_cast<uint16_t>(i);
    }
    for (int k = 0; k < 64; k++) {
      float f0 = k / 64.0f;
      float f1 = (k + 1) / 64.0f;
      int y0 = std::clamp(int(((10.0f * f0) / (1.0f + 9.0f * f0)) * 255.0f + 0.5f), 0, 255);
      int y1 = std::clamp(int(((10.0f * f1) / (1.0f + 9.0f * f1)) * 255.0f + 0.5f), 0, 255);
      s.gamma64_base[k] = static_cast<uint8_t>(y0);
      s.gamma64_diff[k] = static_cast<uint8_t>(std::max(0, y1 - y0));
    }
  } else {
    s.image_sensor = cereal::FrameData::ImageSensor::OX03C10;
    s.pixel_size_mm = 0.003f;
    s.raw_width = 1928;
    s.raw_height = 1224;
    s.active_height = 1208;
    s.frame_offset = 2;
    s.out_scale = 1;
    s.mbus_code = MEDIA_BUS_FMT_SGRBG12_1X12;
    s.pix_fmt = V4L2_PIX_FMT_SGRBG12P;
    s.readout_time_ns = 14697000ULL;
    s.ev_scale = 1.0f;
    s.dc_gain_factor = 7.32f;
    s.exposure_time_min = 2;
    s.exposure_time_max = 2016;
    s.analog_gain_max_idx = 0x36;
    s.gain_regs = kOx03c10GainRegs;
    s.min_ev = (s.exposure_time_min + 1) * kAnalogGains[s.analog_gain_min_idx];
    s.max_ev = s.exposure_time_max * s.dc_gain_factor * kAnalogGains[s.analog_gain_max_idx];
    s.black_level = 0;

    const uint32_t gbr[9] = {
      0x0b6, 0xff1, 0xfda,
      0xfcc, 0x0b9, 0xffb,
      0xfc2, 0xff6, 0x0c9,
    };
    const int map[3] = {2, 0, 1};
    for (int r = 0; r < 3; r++) {
      for (int c = 0; c < 3; c++) {
        s.ccm_rgb[r * 3 + c] = sign_extend_12(gbr[map[r] * 3 + map[c]]);
      }
    }
    struct Knee { float x; float y; };
    const Knee knees[] = {
      {0.0f, 0.0f}, {512.0f, 32.0f}, {768.0f, 64.0f}, {1536.0f, 256.0f},
      {1792.0f, 384.0f}, {2048.0f, 640.0f}, {2304.0f, 1152.0f}, {2560.0f, 2176.0f}, {4095.0f, 4095.0f},
    };
    for (int i = 0; i < 4096; i++) {
      float fx = i / 4095.0f;
      float fy = -0.507089f * std::exp(-12.54124638f * fx) + 0.9655f * std::sqrt(fx) - 0.472597f * fx + 0.507089f;
      s.gamma_lut[i] = static_cast<uint8_t>(std::clamp(int(fy * 255.0f + 0.5f), 0, 255));
      float lin = 4095.0f;
      for (size_t k = 0; k + 1 < std::size(knees); k++) {
        if (i <= knees[k + 1].x) {
          float t = (i - knees[k].x) / (knees[k + 1].x - knees[k].x);
          lin = knees[k].y + t * (knees[k + 1].y - knees[k].y);
          break;
        }
      }
      s.lin_lut[i] = static_cast<uint16_t>(std::clamp(int(lin + 0.5f), 0, 4095));
    }
  }
  return s;
}

static std::string devnode_from_major_minor(uint32_t major, uint32_t minor) {
  std::string uevent = util::read_file(util::string_format("/sys/dev/char/%u:%u/uevent", major, minor));
  size_t pos = uevent.find("DEVNAME=");
  if (pos == std::string::npos) return "";
  pos += 8;
  size_t end = uevent.find('\n', pos);
  std::string name = (end == std::string::npos) ? uevent.substr(pos) : uevent.substr(pos, end - pos);
  return "/dev/" + name;
}

struct MediaEntityInfo {
  uint32_t id = 0;
  std::string name;
  uint32_t pads = 0;
  uint32_t links = 0;
  std::string devnode;
};

struct MediaGraph {
  unique_fd media_fd;
  std::vector<MediaEntityInfo> entities;
  std::vector<struct media_link_desc> links;

  bool open_and_scan(const char *path) {
    media_fd = HANDLE_EINTR(open(path, O_RDWR | O_CLOEXEC));
    if (media_fd < 0) {
      LOGE("failed to open %s: %s", path, strerror(errno));
      return false;
    }

    uint32_t next_id = MEDIA_ENT_ID_FLAG_NEXT;
    while (true) {
      struct media_entity_desc ent = {};
      ent.id = next_id;
      if (HANDLE_EINTR(ioctl(media_fd, MEDIA_IOC_ENUM_ENTITIES, &ent)) < 0) {
        if (errno == EINVAL) break;
        LOGE("MEDIA_IOC_ENUM_ENTITIES failed: %s", strerror(errno));
        return false;
      }
      MediaEntityInfo info;
      info.id = ent.id;
      info.name = ent.name;
      info.pads = ent.pads;
      info.links = ent.links;
      if (ent.dev.major != 0 || ent.dev.minor != 0) {
        info.devnode = devnode_from_major_minor(ent.dev.major, ent.dev.minor);
      }
      entities.push_back(info);
      next_id = ent.id | MEDIA_ENT_ID_FLAG_NEXT;
    }

    for (const auto &ent : entities) {
      if (ent.links == 0) continue;
      std::vector<struct media_pad_desc> pad_buf(ent.pads);
      std::vector<struct media_link_desc> link_buf(ent.links);
      struct media_links_enum le = {};
      le.entity = ent.id;
      le.pads = pad_buf.data();
      le.links = link_buf.data();
      if (HANDLE_EINTR(ioctl(media_fd, MEDIA_IOC_ENUM_LINKS, &le)) == 0) {
        for (const auto &l : link_buf) {
          links.push_back(l);
        }
      }
    }
    return true;
  }

  const MediaEntityInfo *find_by_name(const std::string &name) const {
    for (const auto &e : entities) {
      if (e.name == name) return &e;
    }
    return nullptr;
  }

  const MediaEntityInfo *find_by_id(uint32_t id) const {
    for (const auto &e : entities) {
      if (e.id == id) return &e;
    }
    return nullptr;
  }

  const MediaEntityInfo *find_upstream_of(uint32_t sink_entity_id, uint16_t sink_pad) const {
    for (const auto &l : links) {
      if (l.sink.entity == sink_entity_id && l.sink.index == sink_pad) {
        return find_by_id(l.source.entity);
      }
    }
    return nullptr;
  }

  void reset_mutable_links() {
    for (const auto &l : links) {
      if ((l.flags & MEDIA_LNK_FL_IMMUTABLE) == 0 && (l.flags & MEDIA_LNK_FL_ENABLED) != 0) {
        struct media_link_desc req = l;
        req.flags &= ~MEDIA_LNK_FL_ENABLED;
        HANDLE_EINTR(ioctl(media_fd, MEDIA_IOC_SETUP_LINK, &req));
      }
    }
  }

  bool set_link(const std::string &src_name, uint16_t src_pad,
                const std::string &dst_name, uint16_t dst_pad, bool enable) {
    const auto *src = find_by_name(src_name);
    const auto *dst = find_by_name(dst_name);
    if (!src || !dst) {
      if (enable) {
        LOGE("missing media entity for link %s -> %s", src_name.c_str(), dst_name.c_str());
      }
      return false;
    }
    struct media_link_desc req = {};
    req.source.entity = src->id;
    req.source.index = src_pad;
    req.source.flags = MEDIA_PAD_FL_SOURCE;
    req.sink.entity = dst->id;
    req.sink.index = dst_pad;
    req.sink.flags = MEDIA_PAD_FL_SINK;
    req.flags = enable ? MEDIA_LNK_FL_ENABLED : 0;
    if (HANDLE_EINTR(ioctl(media_fd, MEDIA_IOC_SETUP_LINK, &req)) < 0) {
      if (enable) {
        LOGE("MEDIA_IOC_SETUP_LINK %s:%u -> %s:%u failed: %s",
             src_name.c_str(), src_pad, dst_name.c_str(), dst_pad, strerror(errno));
      }
      return false;
    }
    return true;
  }

  bool enable_link(const std::string &src_name, uint16_t src_pad,
                   const std::string &dst_name, uint16_t dst_pad) {
    return set_link(src_name, src_pad, dst_name, dst_pad, true);
  }
};

static bool set_subdev_fmt(const std::string &devnode, uint32_t pad,
                           uint32_t width, uint32_t height, uint32_t mbus_code) {
  unique_fd fd = HANDLE_EINTR(open(devnode.c_str(), O_RDWR | O_CLOEXEC));
  if (fd < 0) {
    LOGE("open subdev %s failed: %s", devnode.c_str(), strerror(errno));
    return false;
  }
  struct v4l2_subdev_format fmt = {};
  fmt.which = V4L2_SUBDEV_FORMAT_ACTIVE;
  fmt.pad = pad;
  fmt.format.width = width;
  fmt.format.height = height;
  fmt.format.code = mbus_code;
  fmt.format.field = V4L2_FIELD_NONE;
  if (HANDLE_EINTR(ioctl(fd, VIDIOC_SUBDEV_S_FMT, &fmt)) < 0) {
    LOGE("VIDIOC_SUBDEV_S_FMT %s pad %u failed: %s", devnode.c_str(), pad, strerror(errno));
    return false;
  }
  return fmt.format.width == width && fmt.format.height == height && fmt.format.code == mbus_code;
}

static bool set_subdev_selection(const std::string &devnode, uint32_t pad,
                                 uint32_t target, int32_t left, int32_t top,
                                 uint32_t width, uint32_t height) {
  unique_fd fd = HANDLE_EINTR(open(devnode.c_str(), O_RDWR | O_CLOEXEC));
  if (fd < 0) {
    LOGW("open subdev %s for selection failed: %s", devnode.c_str(), strerror(errno));
    return false;
  }
  struct v4l2_subdev_selection sel = {};
  sel.which = V4L2_SUBDEV_FORMAT_ACTIVE;
  sel.pad = pad;
  sel.target = target;
  sel.r.left = left;
  sel.r.top = top;
  sel.r.width = width;
  sel.r.height = height;
  if (HANDLE_EINTR(ioctl(fd, VIDIOC_SUBDEV_S_SELECTION, &sel)) < 0) {
    LOGW("VIDIOC_SUBDEV_S_SELECTION %s pad %u target 0x%x failed: %s",
         devnode.c_str(), pad, target, strerror(errno));
    return false;
  }
  return sel.r.width == width && sel.r.height == height;
}

static bool set_subdev_ctrl_optional(const std::string &devnode, uint32_t cid, int32_t value) {
  unique_fd fd = HANDLE_EINTR(open(devnode.c_str(), O_RDWR | O_CLOEXEC));
  if (fd < 0) return false;
  struct v4l2_control ctrl = {.id = cid, .value = value};
  return HANDLE_EINTR(ioctl(fd, VIDIOC_S_CTRL, &ctrl)) == 0;
}

static uint64_t monotonic_to_boottime_ns(const struct timeval &tv) {
  struct timespec mono = {}, boot = {};
  clock_gettime(CLOCK_MONOTONIC, &mono);
  clock_gettime(CLOCK_BOOTTIME, &boot);
  int64_t mono_ns = static_cast<int64_t>(mono.tv_sec) * 1000000000LL + mono.tv_nsec;
  int64_t boot_ns = static_cast<int64_t>(boot.tv_sec) * 1000000000LL + boot.tv_nsec;
  int64_t ts_ns = static_cast<int64_t>(tv.tv_sec) * 1000000000LL + static_cast<int64_t>(tv.tv_usec) * 1000LL;
  return static_cast<uint64_t>(std::max<int64_t>(0, ts_ns + (boot_ns - mono_ns)));
}

static float grey_fraction_from_hist(const uint32_t hist[256], uint32_t total, int max_bin = 255) {
  if (total == 0) return 0.125f;
  uint32_t eff_total = total;
  if (max_bin < 255) {
    uint32_t non_sat = 0;
    for (int i = 0; i <= max_bin; i++) non_sat += hist[i];
    // Ignore localized highlight glare unless >65% of the metering region is saturated.
    if (non_sat >= total * 35u / 100u) {
      eff_total = non_sat;
    } else {
      max_bin = 255;
    }
  }
  const uint32_t half = eff_total / 2;
  uint32_t acc = 0;
  int med = 0;
  for (med = max_bin; med >= 0; med--) {
    acc += hist[med];
    if (acc >= half) break;
  }
  return med / 256.0f;
}

static float compute_grey_fraction(const uint8_t *y_plane, uint32_t stride,
                                   uint32_t img_w, uint32_t img_h,
                                   Rect ae_xywh, int x_skip, int y_skip, int max_bin = 255) {
  uint32_t hist[256] = {};
  const int x_start = std::max(0, ae_xywh.x);
  const int y_start = std::max(0, ae_xywh.y);
  const int x_end = std::min(ae_xywh.x + ae_xywh.w, static_cast<int>(img_w));
  const int y_end = std::min(ae_xywh.y + ae_xywh.h, static_cast<int>(img_h));
  if (x_start >= x_end || y_start >= y_end || x_skip <= 0 || y_skip <= 0) return 0.125f;

  uint32_t total = 0;
  for (int y = y_start; y < y_end; y += y_skip) {
    const uint8_t *row = y_plane + static_cast<size_t>(y) * stride;
    for (int x = x_start; x < x_end; x += x_skip) {
      hist[row[x]]++;
      total++;
    }
  }
  return grey_fraction_from_hist(hist, total, max_bin);
}

static void build_vignetting_table(std::vector<uint16_t> &vig, uint32_t w, uint32_t h) {
  // Spectra IFE mesh rolloff (ife.h: 0x6c0 = 0x00670067, 0x6c4/0x6c8 = 0x13b1 = 2^19 / 104)
  // steps 104 Bayer pairs (208 raw px) per cell across the 17x13 LUT from (0, 0).
  constexpr float kMeshStep = 104.0f;
  vig.resize(static_cast<size_t>(w) * h);
  for (uint32_t y = 0; y < h; y++) {
    float fy = std::min(static_cast<float>(y) / kMeshStep, 12.0f);
    int r0 = std::min(11, static_cast<int>(fy));
    int r1 = r0 + 1;
    float wy = fy - r0;
    for (uint32_t x = 0; x < w; x++) {
      float fx = std::min(static_cast<float>(x) / kMeshStep, 16.0f);
      int c0 = std::min(15, static_cast<int>(fx));
      int c1 = c0 + 1;
      float wx = fx - c0;

      // Spectra rolloff LUT packs two identical 13-bit Q10 gains: (g << 13) | g.
      float g00 = static_cast<float>(kOs04c10VigLut[r0 * 17 + c0] & 0x1fffu);
      float g01 = static_cast<float>(kOs04c10VigLut[r0 * 17 + c1] & 0x1fffu);
      float g10 = static_cast<float>(kOs04c10VigLut[r1 * 17 + c0] & 0x1fffu);
      float g11 = static_cast<float>(kOs04c10VigLut[r1 * 17 + c1] & 0x1fffu);
      float g = (g00 * (1.0f - wx) + g01 * wx) * (1.0f - wy) +
                (g10 * (1.0f - wx) + g11 * wx) * wy;
      vig[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(std::clamp(int(g + 0.5f), 0, 8191));
    }
  }
}

// 16-pixel-wide 64-segment piecewise-linear gamma matching Spectra IFE hardware.
static inline uint8x16_t gamma16_vqtbl64(int16x8_t v0, int16x8_t v1,
                                         const uint8x16x4_t &t_base, const uint8x16x4_t &t_diff) {
  uint16x8_t u0 = vreinterpretq_u16_s16(v0);
  uint16x8_t u1 = vreinterpretq_u16_s16(v1);
  uint8x16_t idx = vcombine_u8(vshrn_n_u16(u0, 6), vshrn_n_u16(u1, 6));
  const uint16x8_t mask = vdupq_n_u16(63);
  uint8x16_t frac = vcombine_u8(vmovn_u16(vandq_u16(u0, mask)), vmovn_u16(vandq_u16(u1, mask)));
  uint8x16_t base = vqtbl4q_u8(t_base, idx);
  uint8x16_t diff = vqtbl4q_u8(t_diff, idx);
  uint16x8_t lo = vmlal_u8(vshll_n_u8(vget_low_u8(base), 6), vget_low_u8(diff), vget_low_u8(frac));
  uint16x8_t hi = vmlal_high_u8(vshll_high_n_u8(base, 6), diff, frac);
  return vcombine_u8(vqrshrn_n_u16(lo, 6), vqrshrn_n_u16(hi, 6));
}

static inline void unpack_raw12_row16(const uint8_t *src, uint16_t *e_dst, uint16_t *o_dst, uint32_t out_w) {
  const uint8x16_t mask_lo = vdupq_n_u8(0x0f);
  for (uint32_t x = 0; x + 16 <= out_w; x += 16) {
    uint8x16x3_t raw = vld3q_u8(src + static_cast<size_t>(x) * 3);
    uint8x16_t lo_nib = vandq_u8(raw.val[2], mask_lo);
    uint8x16_t hi_nib = vshrq_n_u8(raw.val[2], 4);
    vst1q_u16(e_dst + 1 + x, vorrq_u16(vshll_n_u8(vget_low_u8(raw.val[0]), 4), vmovl_u8(vget_low_u8(lo_nib))));
    vst1q_u16(e_dst + 1 + x + 8, vorrq_u16(vshll_high_n_u8(raw.val[0], 4), vmovl_high_u8(lo_nib)));
    vst1q_u16(o_dst + 1 + x, vorrq_u16(vshll_n_u8(vget_low_u8(raw.val[1]), 4), vmovl_u8(vget_low_u8(hi_nib))));
    vst1q_u16(o_dst + 1 + x + 8, vorrq_u16(vshll_high_n_u8(raw.val[1], 4), vmovl_high_u8(hi_nib)));
  }
  e_dst[0] = e_dst[1];
  e_dst[out_w + 1] = e_dst[out_w];
  o_dst[0] = o_dst[1];
  o_dst[out_w + 1] = o_dst[out_w];
}

template <bool ApplyVig>
static void debayer_os04c10_neon_impl(const uint8_t *raw, uint32_t raw_stride,
                                      uint8_t *y_out, uint8_t *uv_out, uint32_t y_stride,
                                      uint32_t out_w, uint32_t out_h,
                                      const CamssSensorSpec &spec,
                                      const uint16_t *vig_q10,
                                      uint32_t *ae_hist, uint32_t *ae_total, Rect ae_xywh) {
  assert(out_w <= 1344 && (out_w % 16) == 0);
  const uint8x16x4_t t_base = vld1q_u8_x4(spec.gamma64_base);
  const uint8x16x4_t t_diff = vld1q_u8_x4(spec.gamma64_diff);
  const int16_t *ccm = spec.ccm_rgb;
  const int16x8_t v_bl = vdupq_n_s16(spec.black_level);
  const int16x8_t v_zero = vdupq_n_s16(0);
  const int16x8_t v_max12 = vdupq_n_s16(4095);

  alignas(16) uint16_t buf_b[2][1360];
  alignas(16) uint16_t buf_gb[2][1360];
  alignas(16) uint16_t buf_gr[2][1360];
  alignas(16) uint16_t buf_r[2][1360];
  alignas(16) uint8_t r0t[1360], g0t[1360], b0t[1360];
  alignas(16) uint8_t r1t[1360], g1t[1360], b1t[1360];

  auto blend_3_1 = [](uint16x8_t a, uint16x8_t b) -> uint16x8_t {
    return vrhaddq_u16(a, vrhaddq_u16(a, b));
  };

  const int ae_x0 = std::max(0, ae_xywh.x);
  const int ae_y0 = std::max(0, ae_xywh.y);
  const int ae_x1 = std::min(ae_xywh.x + ae_xywh.w, static_cast<int>(out_w));
  const int ae_y1 = std::min(ae_xywh.y + ae_xywh.h, static_cast<int>(out_h));
  const bool do_ae = ae_hist != nullptr && ae_total != nullptr && ae_x0 < ae_x1 && ae_y0 < ae_y1;
  const int ae_k0 = ae_x0 & 3;
  uint32_t local_ae_total = 0;

  auto proc_row = [&](int bg_cur, int bg_nxt, int gr_prv, int gr_cur,
                      const uint16_t *vig_row, uint8_t *y_dst,
                      uint8_t *r_tmp, uint8_t *g_tmp, uint8_t *b_tmp, bool sample_ae) {
    const uint16_t *b0p = buf_b[bg_cur] + 1;
    const uint16_t *b1p = buf_b[bg_nxt] + 1;
    const uint16_t *gb0p = buf_gb[bg_cur] + 1;
    const uint16_t *gb1p = buf_gb[bg_nxt] + 1;
    const uint16_t *gr0p = buf_gr[gr_cur] + 1;
    const uint16_t *gr_up_p = buf_gr[gr_prv] + 1;
    const uint16_t *r0p = buf_r[gr_cur] + 1;
    const uint16_t *r_up_p = buf_r[gr_prv] + 1;

    auto calc_rgb8 = [&](uint32_t x, int16x8_t &rc, int16x8_t &gc, int16x8_t &bc) {
      int16x8_t b, g, r;
      {
        uint16x8_t b00 = vld1q_u16(b0p + x);
        uint16x8_t b10 = vld1q_u16(b0p + x + 1);
        uint16x8_t b01 = vld1q_u16(b1p + x);
        uint16x8_t b11 = vld1q_u16(b1p + x + 1);
        b00 = vminq_u16(b00, vqaddq_u16(vmaxq_u16(vmaxq_u16(b10, b01), b11), vdupq_n_u16(512)));
        uint16x8_t bu = blend_3_1(blend_3_1(b00, b10), blend_3_1(b01, b11));
        b = vmaxq_s16(vsubq_s16(vreinterpretq_s16_u16(bu), v_bl), v_zero);
      }
      {
        uint16x8_t r00 = vld1q_u16(r0p + x);
        uint16x8_t r10 = vld1q_u16(r0p + x - 1);
        uint16x8_t r01 = vld1q_u16(r_up_p + x);
        uint16x8_t r11 = vld1q_u16(r_up_p + x - 1);
        r00 = vminq_u16(r00, vqaddq_u16(vmaxq_u16(vmaxq_u16(r10, r01), r11), vdupq_n_u16(512)));
        uint16x8_t ru = blend_3_1(blend_3_1(r00, r10), blend_3_1(r01, r11));
        r = vmaxq_s16(vsubq_s16(vreinterpretq_s16_u16(ru), v_bl), v_zero);
      }
      {
        uint16x8_t gb00 = vld1q_u16(gb0p + x);
        uint16x8_t gb_l = vld1q_u16(gb0p + x - 1);
        uint16x8_t gb_d = vld1q_u16(gb1p + x);
        uint16x8_t gr00 = vld1q_u16(gr0p + x);
        uint16x8_t gr_r = vld1q_u16(gr0p + x + 1);
        uint16x8_t gr_u = vld1q_u16(gr_up_p + x);
        uint16x8_t ud = vmaxq_u16(gr_u, gb_d);
        gb00 = vminq_u16(gb00, vqaddq_u16(vmaxq_u16(vmaxq_u16(gr00, gb_l), ud), vdupq_n_u16(384)));
        gr00 = vminq_u16(gr00, vqaddq_u16(vmaxq_u16(vmaxq_u16(gb00, gr_r), ud), vdupq_n_u16(384)));
        uint16x8_t g_mid = vrhaddq_u16(gb00, gr00);
        uint16x8_t g_ring = vrhaddq_u16(vrhaddq_u16(gb_l, gr_r), vrhaddq_u16(gr_u, gb_d));
        uint16x8_t gu = blend_3_1(g_mid, g_ring);
        g = vmaxq_s16(vsubq_s16(vreinterpretq_s16_u16(gu), v_bl), v_zero);
      }
      if constexpr (ApplyVig) {
        // vqrdmulhq_s16(ch << 3, vig << 2) == round((ch * vig) / 1024); max 4095*8191>>10 = 32756 <= INT16_MAX.
        int16x8_t vg_s = vshlq_n_s16(vreinterpretq_s16_u16(vld1q_u16(vig_row + x)), 2);
        r = vminq_s16(vqrdmulhq_s16(vshlq_n_s16(r, 3), vg_s), v_max12);
        g = vminq_s16(vqrdmulhq_s16(vshlq_n_s16(g, 3), vg_s), v_max12);
        b = vminq_s16(vqrdmulhq_s16(vshlq_n_s16(b, 3), vg_s), v_max12);
      }
      auto ccm_ch = [&](int16_t a0, int16_t a1, int16_t a2) -> int16x8_t {
        int32x4_t lo = vmlal_n_s16(vmlal_n_s16(vmull_n_s16(vget_low_s16(r), a0), vget_low_s16(g), a1), vget_low_s16(b), a2);
        int32x4_t hi = vmlal_n_s16(vmlal_n_s16(vmull_n_s16(vget_high_s16(r), a0), vget_high_s16(g), a1), vget_high_s16(b), a2);
        return vminq_s16(vmaxq_s16(vcombine_s16(vqrshrn_n_s32(lo, 7), vqrshrn_n_s32(hi, 7)), v_zero), v_max12);
      };
      rc = ccm_ch(ccm[0], ccm[1], ccm[2]);
      gc = ccm_ch(ccm[3], ccm[4], ccm[5]);
      bc = ccm_ch(ccm[6], ccm[7], ccm[8]);
    };

    for (uint32_t x = 0; x < out_w; x += 16) {
      int16x8_t rc0, gc0, bc0, rc1, gc1, bc1;
      calc_rgb8(x, rc0, gc0, bc0);
      calc_rgb8(x + 8, rc1, gc1, bc1);
      uint8x16_t vr = gamma16_vqtbl64(rc0, rc1, t_base, t_diff);
      uint8x16_t vg = gamma16_vqtbl64(gc0, gc1, t_base, t_diff);
      uint8x16_t vb = gamma16_vqtbl64(bc0, bc1, t_base, t_diff);
      vst1q_u8(r_tmp + x, vr);
      vst1q_u8(g_tmp + x, vg);
      vst1q_u8(b_tmp + x, vb);
      uint16x8_t ylo = vmlal_u8(vmlal_u8(vmlal_u8(vdupq_n_u16(16 * 256), vget_low_u8(vr), vdup_n_u8(66)),
                                         vget_low_u8(vg), vdup_n_u8(130)),
                                vget_low_u8(vb), vdup_n_u8(26));
      uint16x8_t yhi = vmlal_high_u8(vmlal_high_u8(vmlal_high_u8(vdupq_n_u16(16 * 256), vr, vdupq_n_u8(66)),
                                                   vg, vdupq_n_u8(130)),
                                     vb, vdupq_n_u8(26));
      vst1q_u8(y_dst + x, vcombine_u8(vqrshrn_n_u16(ylo, 8), vqrshrn_n_u16(yhi, 8)));

      if (sample_ae) {
        for (int k = ae_k0; k < 16; k += 4) {
          const int ax = static_cast<int>(x) + k;
          if (ax >= ae_x0 && ax < ae_x1) {
            ae_hist[y_dst[ax]]++;
            local_ae_total++;
          }
        }
      }
    }
  };

  unpack_raw12_row16(raw + static_cast<size_t>(1) * raw_stride, buf_gr[0], buf_r[0], out_w);
  unpack_raw12_row16(raw + static_cast<size_t>(0) * raw_stride, buf_b[0], buf_gb[0], out_w);
  int cur_bg = 0, cur_gr = 0;

  for (uint32_t oy = 0; oy < out_h; oy += 2) {
    const int nxt_gr = 1 - cur_gr;
    const int nxt_bg = 1 - cur_bg;
    unpack_raw12_row16(raw + static_cast<size_t>(oy * 2 + 1) * raw_stride, buf_gr[nxt_gr], buf_r[nxt_gr], out_w);
    unpack_raw12_row16(raw + static_cast<size_t>(oy * 2 + 2) * raw_stride, buf_b[nxt_bg], buf_gb[nxt_bg], out_w);

    const bool sample_y0 = do_ae && static_cast<int>(oy) >= ae_y0 && static_cast<int>(oy) < ae_y1 &&
                           ((static_cast<int>(oy) - ae_y0) & 3) == 0;
    proc_row(cur_bg, nxt_bg, cur_gr, nxt_gr,
             ApplyVig ? (vig_q10 + static_cast<size_t>(oy) * out_w) : nullptr,
             y_out + static_cast<size_t>(oy) * y_stride, r0t, g0t, b0t, sample_y0);

    const int nxt_gr2 = cur_gr;
    int nxt_bg2 = cur_bg;
    unpack_raw12_row16(raw + static_cast<size_t>(oy * 2 + 3) * raw_stride, buf_gr[nxt_gr2], buf_r[nxt_gr2], out_w);
    if (oy + 2 < out_h) {
      unpack_raw12_row16(raw + static_cast<size_t>(oy * 2 + 4) * raw_stride, buf_b[nxt_bg2], buf_gb[nxt_bg2], out_w);
    } else {
      nxt_bg2 = nxt_bg;
    }

    const bool sample_y1 = do_ae && static_cast<int>(oy + 1) >= ae_y0 && static_cast<int>(oy + 1) < ae_y1 &&
                           ((static_cast<int>(oy + 1) - ae_y0) & 3) == 0;
    proc_row(nxt_bg, nxt_bg2, nxt_gr, nxt_gr2,
             ApplyVig ? (vig_q10 + static_cast<size_t>(oy + 1) * out_w) : nullptr,
             y_out + static_cast<size_t>(oy + 1) * y_stride, r1t, g1t, b1t, sample_y1);

    uint8_t *uv_dst = uv_out + static_cast<size_t>(oy / 2) * y_stride;
    for (uint32_t x = 0; x < out_w; x += 16) {
      uint8x16_t r0 = vld1q_u8(r0t + x), r1 = vld1q_u8(r1t + x);
      uint8x16_t g0 = vld1q_u8(g0t + x), g1 = vld1q_u8(g1t + x);
      uint8x16_t b0 = vld1q_u8(b0t + x), b1 = vld1q_u8(b1t + x);
      int16x8_t r_avg = vreinterpretq_s16_u16(vrshrq_n_u16(vaddq_u16(vpaddlq_u8(r0), vpaddlq_u8(r1)), 2));
      int16x8_t g_avg = vreinterpretq_s16_u16(vrshrq_n_u16(vaddq_u16(vpaddlq_u8(g0), vpaddlq_u8(g1)), 2));
      int16x8_t b_avg = vreinterpretq_s16_u16(vrshrq_n_u16(vaddq_u16(vpaddlq_u8(b0), vpaddlq_u8(b1)), 2));
      int16x8_t du = vmlaq_n_s16(vmlaq_n_s16(vmulq_n_s16(r_avg, -38), g_avg, -74), b_avg, 112);
      int16x8_t dv = vmlaq_n_s16(vmlaq_n_s16(vmulq_n_s16(r_avg, 112), g_avg, -94), b_avg, -18);
      uint8x8_t u8 = vadd_u8(vreinterpret_u8_s8(vrshrn_n_s16(du, 8)), vdup_n_u8(128));
      uint8x8_t v8 = vadd_u8(vreinterpret_u8_s8(vrshrn_n_s16(dv, 8)), vdup_n_u8(128));
      uint8x8x2_t uv_pair = {{u8, v8}};
      vst2_u8(uv_dst + x, uv_pair);
    }
    cur_bg = nxt_bg2;
    cur_gr = nxt_gr2;
  }
  if (ae_total != nullptr) {
    *ae_total = local_ae_total;
  }
}

static void debayer_os04c10_neon(const uint8_t *raw, uint32_t raw_stride,
                                 uint8_t *y_out, uint8_t *uv_out, uint32_t y_stride,
                                 uint32_t out_w, uint32_t out_h,
                                 const CamssSensorSpec &spec,
                                 const uint16_t *vig_q10,
                                 uint32_t *ae_hist, uint32_t *ae_total, Rect ae_xywh) {
  if (vig_q10) {
    debayer_os04c10_neon_impl<true>(raw, raw_stride, y_out, uv_out, y_stride, out_w, out_h, spec, vig_q10, ae_hist, ae_total, ae_xywh);
  } else {
    debayer_os04c10_neon_impl<false>(raw, raw_stride, y_out, uv_out, y_stride, out_w, out_h, spec, nullptr, ae_hist, ae_total, ae_xywh);
  }
}

static void debayer_ox03c10(const uint8_t *raw, uint32_t raw_stride,
                            uint8_t *y_out, uint8_t *uv_out, uint32_t y_stride,
                            uint32_t out_w, uint32_t out_h,
                            const CamssSensorSpec &spec) {
  auto sample12 = [&](const uint8_t *row, uint32_t x) -> uint16_t {
    const uint8_t *p = row + (x >> 1) * 3;
    return (x & 1u) ? static_cast<uint16_t>((p[1] << 4) | (p[2] >> 4))
                    : static_cast<uint16_t>((p[0] << 4) | (p[2] & 0x0f));
  };

  for (uint32_t y = 0; y < out_h; y += 2) {
    const uint8_t *r0 = raw + static_cast<size_t>(y + spec.frame_offset) * raw_stride;
    const uint8_t *r1 = raw + static_cast<size_t>(y + spec.frame_offset + 1) * raw_stride;
    uint8_t *y0_dst = y_out + static_cast<size_t>(y) * y_stride;
    uint8_t *y1_dst = y_out + static_cast<size_t>(y + 1) * y_stride;
    uint8_t *uv_dst = uv_out + static_cast<size_t>(y / 2) * y_stride;

    for (uint32_t x = 0; x < out_w; x += 2) {
      int gr = spec.lin_lut[sample12(r0, x)];
      int r = spec.lin_lut[sample12(r0, x + 1)];
      int b = spec.lin_lut[sample12(r1, x)];
      int gb = spec.lin_lut[sample12(r1, x + 1)];
      int g = (gr + gb + 1) >> 1;

      int rc = std::clamp((spec.ccm_rgb[0] * r + spec.ccm_rgb[1] * g + spec.ccm_rgb[2] * b + 64) >> 7, 0, 4095);
      int gc = std::clamp((spec.ccm_rgb[3] * r + spec.ccm_rgb[4] * g + spec.ccm_rgb[5] * b + 64) >> 7, 0, 4095);
      int bc = std::clamp((spec.ccm_rgb[6] * r + spec.ccm_rgb[7] * g + spec.ccm_rgb[8] * b + 64) >> 7, 0, 4095);

      uint8_t rg = spec.gamma_lut[rc];
      uint8_t gg = spec.gamma_lut[gc];
      uint8_t bg = spec.gamma_lut[bc];

      uint8_t yv = static_cast<uint8_t>(std::clamp(16 + ((66 * rg + 130 * gg + 26 * bg + 128) >> 8), 0, 255));
      uint8_t uv = static_cast<uint8_t>(std::clamp(128 + ((-38 * rg - 74 * gg + 112 * bg + 128) >> 8), 0, 255));
      uint8_t vv = static_cast<uint8_t>(std::clamp(128 + ((112 * rg - 94 * gg - 18 * bg + 128) >> 8), 0, 255));

      y0_dst[x] = yv;
      y0_dst[x + 1] = yv;
      y1_dst[x] = yv;
      y1_dst[x + 1] = yv;
      uv_dst[x] = uv;
      uv_dst[x + 1] = vv;
    }
  }
}

struct V4lBuffer {
  void *addr = nullptr;
  size_t length = 0;
  int dmabuf_fd = -1;
};

class CamssCamera {
public:
  CamssCameraConfig cc;
  CamssSensorSpec spec;
  bool enabled = false;
  bool streaming = false;
  ActivePipeline pipeline = ActivePipeline::CPU_NEON;

  unique_fd video_fd;
  unique_fd sensor_fd;
  std::array<V4lBuffer, V4L_BUF_COUNT> v4l_bufs = {};

  GpuIsp *gpu_isp = nullptr;
  bool vipc_registered_gpu = false;
  uint32_t pix_buf_count = 0;
  uint32_t pix_next_q_idx = 0;

  uint32_t raw_bytesperline = 0;
  uint32_t out_w = 0;
  uint32_t out_h = 0;
  uint32_t y_stride = 0;
  uint32_t y_height = 0;
  uint32_t uv_height = 0;
  uint32_t uv_offset = 0;
  uint32_t yuv_size = 0;
  std::vector<uint16_t> vig_q10;

  VisionIpcServer *vipc = nullptr;
  std::unique_ptr<PubMaster> pm;
  int vipc_buf_idx = 0;
  uint32_t frame_id = 0;
  uint32_t request_id = 0;

  int exposure_time = 16;
  bool dc_gain_enabled = false;
  int dc_gain_weight = 1;
  int gain_idx = 0;
  float analog_gain_frac = 1.0f;
  int last_sent_exp = -1;
  int last_sent_gain_reg = -1;
  float cur_ev[3] = {};
  float measured_grey_fraction = 0.0f;
  float target_grey_fraction = 0.125f;
  float fl_pix = 0.0f;
  Rect ae_xywh = {};

  explicit CamssCamera(const CamssCameraConfig &cfg) : cc(cfg), enabled(cfg.enabled) {}

  ~CamssCamera() { close_camera(); }

  float get_gain_factor() const {
    return 1.0f + dc_gain_weight * (spec.dc_gain_factor - 1.0f) / spec.dc_gain_max_weight;
  }

  bool queue_pix_buffer(uint32_t idx) {
    VisionBuf *vbuf = vipc->get_buffer(cc.stream_type, static_cast<int>(idx));
    struct v4l2_plane planes[1] = {};
    planes[0].m.fd = vbuf->fd;
    planes[0].length = static_cast<uint32_t>(vbuf->len);
    planes[0].data_offset = 0;
    struct v4l2_buffer buf = {};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    buf.memory = V4L2_MEMORY_DMABUF;
    buf.index = idx;
    buf.length = 1;
    buf.m.planes = planes;
    return HANDLE_EINTR(ioctl(video_fd, VIDIOC_QBUF, &buf)) == 0;
  }

  bool try_init_pix_pipeline(MediaGraph &graph, const MediaEntityInfo *sensor_ent,
                             const MediaEntityInfo *csiphy, const MediaEntityInfo *csid) {
    if (cc.camera_num >= 2) return false;  // Cam 2 (IFE_LITE) is RDI-only.

    const std::string csiphy_name = util::string_format("msm_csiphy%d", cc.camera_num);
    const std::string csid_name = util::string_format("msm_csid%d", cc.camera_num);
    const std::string vfe_pix_name = util::string_format("msm_vfe%d_pix", cc.camera_num);
    const std::string vfe_vid_name = util::string_format("msm_vfe%d_video3", cc.camera_num);

    const auto *vfe_pix = graph.find_by_name(vfe_pix_name);
    const auto *vfe_vid = graph.find_by_name(vfe_vid_name);
    if (!vfe_pix || !vfe_vid || vfe_pix->devnode.empty() || vfe_vid->devnode.empty()) {
      return false;
    }

    auto cleanup_pix = [&]() {
      reset_fd(video_fd);
      graph.set_link(csid_name, 4, vfe_pix_name, 0, false);
    };

    if (!graph.enable_link(csiphy_name, 1, csid_name, 0) ||
        !graph.enable_link(csid_name, 4, vfe_pix_name, 0)) {
      cleanup_pix();
      return false;
    }

    if (!set_subdev_fmt(sensor_ent->devnode, 0, spec.raw_width, spec.raw_height, spec.mbus_code) ||
        !set_subdev_fmt(csiphy->devnode, 0, spec.raw_width, spec.raw_height, spec.mbus_code) ||
        !set_subdev_fmt(csid->devnode, 0, spec.raw_width, spec.raw_height, spec.mbus_code)) {
      cleanup_pix();
      return false;
    }

    // OX03C10 crops 2 embedded top lines via CSID IPP pad 4 before entering VFE PIX.
    if (spec.frame_offset > 0 || spec.active_height < spec.raw_height) {
      if (!set_subdev_selection(csid->devnode, 4, V4L2_SEL_TGT_CROP,
                                0, static_cast<int32_t>(spec.frame_offset),
                                spec.raw_width, spec.active_height)) {
        cleanup_pix();
        return false;
      }
    }

    if (!set_subdev_fmt(vfe_pix->devnode, 0, spec.raw_width, spec.active_height, spec.mbus_code) ||
        !set_subdev_selection(vfe_pix->devnode, 0, V4L2_SEL_TGT_COMPOSE, 0, 0, out_w, out_h) ||
        !set_subdev_fmt(vfe_pix->devnode, 1, out_w, out_h, MEDIA_BUS_FMT_YUYV8_1_5X8) ||
        !set_subdev_selection(vfe_pix->devnode, 1, V4L2_SEL_TGT_CROP, 0, 0, out_w, out_h)) {
      cleanup_pix();
      return false;
    }

    // Optional VFE 170 ISP subdev controls (preset + LSC vignetting toggle).
    set_subdev_ctrl_optional(vfe_pix->devnode, V4L2_CID_QCOM_VFE170_ISP_PRESET, spec.is_os04c10 ? 2 : 3);
    set_subdev_ctrl_optional(vfe_pix->devnode, V4L2_CID_QCOM_VFE170_LSC, cc.vignetting_correction ? 1 : 0);

    reset_fd(video_fd, HANDLE_EINTR(open(vfe_vid->devnode.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC)));
    if (video_fd < 0) {
      LOGW("cam %d: failed to open PIX node %s: %s", cc.camera_num, vfe_vid->devnode.c_str(), strerror(errno));
      cleanup_pix();
      return false;
    }

    // Request 1-plane NV12 with Venus/VisionIPC slice-aligned sizeimage so kernel maps
    // addr[1] = addr[0] + y_stride * y_height (uv_offset) on single-fd VisionBuf DMABUFs.
    const uint32_t expected_nv12_size = y_stride * y_height * 3 / 2;
    struct v4l2_format fmt = {};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    fmt.fmt.pix_mp.width = out_w;
    fmt.fmt.pix_mp.height = out_h;
    fmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_NV12;
    fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
    fmt.fmt.pix_mp.num_planes = 1;
    fmt.fmt.pix_mp.plane_fmt[0].bytesperline = y_stride;
    fmt.fmt.pix_mp.plane_fmt[0].sizeimage = expected_nv12_size;
    if (HANDLE_EINTR(ioctl(video_fd, VIDIOC_S_FMT, &fmt)) < 0) {
      LOGW("cam %d: PIX VIDIOC_S_FMT(NV12) rejected (%s), falling back", cc.camera_num, strerror(errno));
      cleanup_pix();
      return false;
    }

    if (fmt.fmt.pix_mp.pixelformat != V4L2_PIX_FMT_NV12 ||
        fmt.fmt.pix_mp.width != out_w || fmt.fmt.pix_mp.height != out_h ||
        fmt.fmt.pix_mp.plane_fmt[0].bytesperline != y_stride ||
        fmt.fmt.pix_mp.plane_fmt[0].sizeimage != expected_nv12_size ||
        expected_nv12_size > yuv_size) {
      LOGW("cam %d: PIX NV12 layout mismatch (got %ux%u bpl=%u sz=%u, expected %ux%u bpl=%u sz=%u), falling back",
           cc.camera_num, fmt.fmt.pix_mp.width, fmt.fmt.pix_mp.height,
           fmt.fmt.pix_mp.plane_fmt[0].bytesperline, fmt.fmt.pix_mp.plane_fmt[0].sizeimage,
           out_w, out_h, y_stride, expected_nv12_size);
      cleanup_pix();
      return false;
    }

    // Request 1:1 V4L2 buffer slots for all VisionIPC buffers so vb2 caches SMMU IOMMU
    // mappings per index while only V4L_BUF_COUNT frames are actively queued in HW DMA.
    struct v4l2_requestbuffers req = {};
    req.count = VIPC_BUFFER_COUNT;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    req.memory = V4L2_MEMORY_DMABUF;
    if (HANDLE_EINTR(ioctl(video_fd, VIDIOC_REQBUFS, &req)) < 0 ||
        req.count < V4L_BUF_COUNT || req.count > VIPC_BUFFER_COUNT) {
      LOGW("cam %d: PIX VIDIOC_REQBUFS(DMABUF) failed (%s, count=%u), falling back",
           cc.camera_num, strerror(errno), req.count);
      cleanup_pix();
      return false;
    }
    pix_buf_count = req.count;

    const uint32_t init_q = std::min<uint32_t>(V4L_BUF_COUNT, pix_buf_count - 1);
    for (uint32_t i = 0; i < init_q; i++) {
      if (!queue_pix_buffer(i)) {
        LOGW("cam %d: PIX initial VIDIOC_QBUF(DMABUF) %u failed (%s), falling back",
             cc.camera_num, i, strerror(errno));
        cleanup_pix();
        return false;
      }
    }
    pix_next_q_idx = init_q % pix_buf_count;
    pipeline = ActivePipeline::HW_PIX;
    LOGW("cam %d (%s): HW IFE PIX NV12 active (%s -> %s, %ux%u bpl=%u, zero-copy DMABUF x%u)",
         cc.camera_num, cc.publish_name, vfe_pix_name.c_str(), vfe_vid->devnode.c_str(),
         out_w, out_h, y_stride, pix_buf_count);
    return true;
  }

  bool init_rdi_pipeline(MediaGraph &graph, const MediaEntityInfo *sensor_ent,
                         const MediaEntityInfo *csiphy, const MediaEntityInfo *csid,
                         CamssMode mode, const std::function<GpuIsp *()> &get_gpu_isp) {
    const std::string csiphy_name = util::string_format("msm_csiphy%d", cc.camera_num);
    const std::string csid_name = util::string_format("msm_csid%d", cc.camera_num);
    const std::string vfe_rdi_name = util::string_format("msm_vfe%d_rdi0", cc.camera_num);
    const std::string vfe_vid_name = util::string_format("msm_vfe%d_video0", cc.camera_num);

    const auto *vfe_rdi = graph.find_by_name(vfe_rdi_name);
    const auto *vfe_vid = graph.find_by_name(vfe_vid_name);
    if (!vfe_rdi || !vfe_vid) {
      LOGE("cam %d: missing CAMSS RDI0 entities", cc.camera_num);
      return false;
    }

    if (!graph.enable_link(csiphy_name, 1, csid_name, 0) ||
        !graph.enable_link(csid_name, 1, vfe_rdi_name, 0)) {
      return false;
    }

    if (!set_subdev_fmt(sensor_ent->devnode, 0, spec.raw_width, spec.raw_height, spec.mbus_code) ||
        !set_subdev_fmt(csiphy->devnode, 0, spec.raw_width, spec.raw_height, spec.mbus_code) ||
        !set_subdev_fmt(csid->devnode, 0, spec.raw_width, spec.raw_height, spec.mbus_code) ||
        !set_subdev_fmt(vfe_rdi->devnode, 0, spec.raw_width, spec.raw_height, spec.mbus_code)) {
      return false;
    }

    reset_fd(video_fd, HANDLE_EINTR(open(vfe_vid->devnode.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC)));
    if (video_fd < 0) {
      LOGE("cam %d: failed to open video node %s: %s", cc.camera_num, vfe_vid->devnode.c_str(), strerror(errno));
      return false;
    }

    struct v4l2_format fmt = {};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    fmt.fmt.pix_mp.width = spec.raw_width;
    fmt.fmt.pix_mp.height = spec.raw_height;
    fmt.fmt.pix_mp.pixelformat = spec.pix_fmt;
    fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
    fmt.fmt.pix_mp.num_planes = 1;
    if (HANDLE_EINTR(ioctl(video_fd, VIDIOC_S_FMT, &fmt)) < 0) {
      LOGE("cam %d: VIDIOC_S_FMT failed: %s", cc.camera_num, strerror(errno));
      return false;
    }
    raw_bytesperline = fmt.fmt.pix_mp.plane_fmt[0].bytesperline;

    struct v4l2_requestbuffers req = {};
    req.count = V4L_BUF_COUNT;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    req.memory = V4L2_MEMORY_MMAP;
    if (HANDLE_EINTR(ioctl(video_fd, VIDIOC_REQBUFS, &req)) < 0 || req.count < 2) {
      LOGE("cam %d: VIDIOC_REQBUFS failed: %s", cc.camera_num, strerror(errno));
      return false;
    }

    for (uint32_t i = 0; i < V4L_BUF_COUNT; i++) {
      struct v4l2_plane planes[1] = {};
      struct v4l2_buffer buf = {};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
      buf.memory = V4L2_MEMORY_MMAP;
      buf.index = i;
      buf.length = 1;
      buf.m.planes = planes;
      if (HANDLE_EINTR(ioctl(video_fd, VIDIOC_QUERYBUF, &buf)) < 0) {
        LOGE("cam %d: VIDIOC_QUERYBUF %u failed: %s", cc.camera_num, i, strerror(errno));
        return false;
      }
      void *addr = mmap(nullptr, planes[0].length, PROT_READ | PROT_WRITE, MAP_SHARED, video_fd, planes[0].m.mem_offset);
      if (addr == MAP_FAILED) {
        LOGE("cam %d: mmap buf %u failed: %s", cc.camera_num, i, strerror(errno));
        return false;
      }
      v4l_bufs[i] = {addr, planes[0].length, -1};

      if (HANDLE_EINTR(ioctl(video_fd, VIDIOC_QBUF, &buf)) < 0) {
        LOGE("cam %d: initial VIDIOC_QBUF %u failed: %s", cc.camera_num, i, strerror(errno));
        return false;
      }
    }

    pipeline = ActivePipeline::CPU_NEON;
    if (mode != CamssMode::CPU && spec.is_os04c10 &&
        GpuIsp::supports_geometry(spec.raw_width, spec.raw_height, raw_bytesperline,
                                  out_w, out_h, y_stride, uv_offset)) {
      GpuIsp *isp = get_gpu_isp ? get_gpu_isp() : nullptr;
      if (isp && isp->is_ready()) {
        bool gpu_ok = true;
        for (uint32_t i = 0; i < V4L_BUF_COUNT; i++) {
          struct v4l2_exportbuffer expbuf = {};
          expbuf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
          expbuf.index = i;
          expbuf.plane = 0;
          expbuf.flags = O_RDONLY | O_CLOEXEC;
          if (HANDLE_EINTR(ioctl(video_fd, VIDIOC_EXPBUF, &expbuf)) < 0) {
            LOGW("cam %d: VIDIOC_EXPBUF %u failed (%s), falling back to CPU NEON",
                 cc.camera_num, i, strerror(errno));
            gpu_ok = false;
            break;
          }
          v4l_bufs[i].dmabuf_fd = expbuf.fd;
          if (!isp->register_v4l_buf(expbuf.fd, raw_bytesperline, spec.raw_height)) {
            LOGW("cam %d: GPU import of V4L2 buf %u failed, falling back to CPU NEON", cc.camera_num, i);
            gpu_ok = false;
            break;
          }
        }
        if (gpu_ok) {
          for (int i = 0; i < VIPC_BUFFER_COUNT; i++) {
            VisionBuf *b = vipc->get_buffer(cc.stream_type, i);
            if (!isp->register_vipc_buf(b->fd, out_w, out_h, y_stride, uv_offset)) {
              LOGW("cam %d: GPU import of VIPC buf %d failed, falling back to CPU NEON", cc.camera_num, i);
              gpu_ok = false;
              break;
            }
          }
        }
        if (gpu_ok) {
          gpu_isp = isp;
          vipc_registered_gpu = true;
          pipeline = ActivePipeline::GPU_ISP;
          LOGW("cam %d (%s): Zero-Copy Adreno 630 GPU ISP active (%s, raw_bpl=%u -> %ux%u y_bpl=%u)",
               cc.camera_num, cc.publish_name, vfe_vid->devnode.c_str(),
               raw_bytesperline, out_w, out_h, y_stride);
        } else {
          for (auto &vb : v4l_bufs) {
            if (vb.dmabuf_fd >= 0) {
              isp->unregister_v4l_buf(vb.dmabuf_fd);
              close(vb.dmabuf_fd);
              vb.dmabuf_fd = -1;
            }
          }
          for (int i = 0; i < VIPC_BUFFER_COUNT; i++) {
            isp->unregister_vipc_buf(vipc->get_buffer(cc.stream_type, i)->fd);
          }
        }
      }
    }

    if (pipeline == ActivePipeline::CPU_NEON) {
      if (cc.vignetting_correction && spec.is_os04c10) {
        build_vignetting_table(vig_q10, out_w, out_h);
      }
      LOGW("cam %d (%s): CPU NEON ISP active (%s, raw_bpl=%u -> %ux%u)",
           cc.camera_num, cc.publish_name, vfe_vid->devnode.c_str(),
           raw_bytesperline, out_w, out_h);
    }
    return true;
  }

  bool init(MediaGraph &graph, VisionIpcServer *v, CamssMode mode,
            const std::function<GpuIsp *()> &get_gpu_isp) {
    vipc = v;
    if (!enabled) return true;

    const std::string csiphy_name = util::string_format("msm_csiphy%d", cc.camera_num);
    const std::string csid_name = util::string_format("msm_csid%d", cc.camera_num);

    const auto *csiphy = graph.find_by_name(csiphy_name);
    const auto *csid = graph.find_by_name(csid_name);
    if (!csiphy || !csid) {
      LOGE("cam %d: missing CAMSS CSIPHY/CSID entities", cc.camera_num);
      enabled = false;
      return false;
    }

    const auto *sensor_ent = graph.find_upstream_of(csiphy->id, 0);
    if (!sensor_ent || sensor_ent->devnode.empty()) {
      LOGW("cam %d: no sensor attached to %s, disabling", cc.camera_num, csiphy_name.c_str());
      enabled = false;
      return false;
    }

    const bool is_os04 = sensor_ent->name.find("os04c10") != std::string::npos;
    spec = make_sensor_spec(is_os04);
    LOGW("cam %d (%s): sensor '%s' (%s)", cc.camera_num, cc.publish_name,
         sensor_ent->name.c_str(), sensor_ent->devnode.c_str());

    reset_fd(sensor_fd, HANDLE_EINTR(open(sensor_ent->devnode.c_str(), O_RDWR | O_CLOEXEC)));
    if (sensor_fd < 0) {
      LOGE("cam %d: failed to open sensor subdev %s: %s", cc.camera_num, sensor_ent->devnode.c_str(), strerror(errno));
      enabled = false;
      return false;
    }

    out_w = spec.raw_width / spec.out_scale;
    out_h = spec.active_height / spec.out_scale;
    std::tie(y_stride, y_height, uv_height, yuv_size) = get_nv12_info(out_w, out_h);
    uv_offset = y_stride * y_height;

    vipc->create_buffers_with_sizes(cc.stream_type, VIPC_BUFFER_COUNT, out_w, out_h, yuv_size, y_stride, uv_offset);
    for (int i = 0; i < VIPC_BUFFER_COUNT; i++) {
      VisionBuf *b = vipc->get_buffer(cc.stream_type, i);
      struct dma_buf_sync start_sync = {.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE};
      HANDLE_EINTR(ioctl(b->fd, DMA_BUF_IOCTL_SYNC, &start_sync));
      memset(b->y, 16, static_cast<size_t>(y_stride) * y_height);
      memset(b->uv, 128, static_cast<size_t>(y_stride) * uv_height);
      b->sync(VISIONBUF_SYNC_TO_DEVICE);
    }

    bool pipeline_ok = false;
    if ((mode == CamssMode::AUTO || mode == CamssMode::PIX) && cc.camera_num < 2) {
      pipeline_ok = try_init_pix_pipeline(graph, sensor_ent, csiphy, csid);
    }
    if (!pipeline_ok) {
      pipeline_ok = init_rdi_pipeline(graph, sensor_ent, csiphy, csid, mode, get_gpu_isp);
    }
    if (!pipeline_ok) {
      enabled = false;
      return false;
    }

    pm = std::make_unique<PubMaster>(std::vector<const char *>{cc.publish_name});

    fl_pix = cc.focal_len / spec.pixel_size_mm / spec.out_scale;
    init_ae_rect();
    dc_gain_weight = spec.dc_gain_min_weight;
    gain_idx = spec.analog_gain_rec_idx;
    analog_gain_frac = kAnalogGains[gain_idx];
    cur_ev[0] = cur_ev[1] = cur_ev[2] = get_gain_factor() * analog_gain_frac * exposure_time;

    return true;
  }

  bool start_stream() {
    if (!enabled) return true;
    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    if (HANDLE_EINTR(ioctl(video_fd, VIDIOC_STREAMON, &type)) < 0) {
      LOGE("cam %d: VIDIOC_STREAMON failed: %s", cc.camera_num, strerror(errno));
      enabled = false;
      return false;
    }
    streaming = true;
    apply_sensor_exposure(exposure_time, gain_idx);
    return true;
  }

  void close_camera() {
    if (streaming && video_fd >= 0) {
      enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
      HANDLE_EINTR(ioctl(video_fd, VIDIOC_STREAMOFF, &type));
      streaming = false;
    }
    if (gpu_isp) {
      for (auto &b : v4l_bufs) {
        if (b.dmabuf_fd >= 0) {
          gpu_isp->unregister_v4l_buf(b.dmabuf_fd);
        }
      }
      if (vipc_registered_gpu && vipc) {
        for (int i = 0; i < VIPC_BUFFER_COUNT; i++) {
          gpu_isp->unregister_vipc_buf(vipc->get_buffer(cc.stream_type, i)->fd);
        }
        vipc_registered_gpu = false;
      }
      gpu_isp = nullptr;
    }
    for (auto &b : v4l_bufs) {
      if (b.dmabuf_fd >= 0) {
        close(b.dmabuf_fd);
        b.dmabuf_fd = -1;
      }
      if (b.addr) {
        munmap(b.addr, b.length);
        b.addr = nullptr;
        b.length = 0;
      }
    }
    reset_fd(video_fd);
    reset_fd(sensor_fd);
  }

  void init_ae_rect() {
    // Wide road camera (cam 0) excludes hood/dashboard/A-pillars while keeping horizon/road balance.
    const std::array<std::pair<Rect, float>, 3> ae_targets = {{
      {{232, 518, 1464, 206}, 567.0f},
      {{96, 160, 1734, 986}, 2648.0f},
      {{96, 242, 1736, 906}, 567.0f},
    }};
    const int h_ref = 1208;
    const auto &[xywh_ref, fl_ref] = ae_targets[cc.camera_num];
    ae_xywh = {
      std::max(0, static_cast<int>(out_w) / 2 - static_cast<int>(fl_pix / fl_ref * xywh_ref.w / 2)),
      std::max(0, static_cast<int>(out_h) / 2 - static_cast<int>(fl_pix / fl_ref * (h_ref / 2 - xywh_ref.y))),
      std::min(static_cast<int>(fl_pix / fl_ref * xywh_ref.w),
               static_cast<int>(out_w) / 2 + static_cast<int>(fl_pix / fl_ref * xywh_ref.w / 2)),
      std::min(static_cast<int>(fl_pix / fl_ref * xywh_ref.h),
               static_cast<int>(out_h) / 2 + static_cast<int>(fl_pix / fl_ref * (h_ref / 2 - xywh_ref.y))),
    };
  }

  void apply_sensor_exposure(int exp_lines, int g_idx) {
    if (sensor_fd < 0) return;
    const int32_t gain_reg = spec.gain_regs[g_idx];
    const bool exp_changed = (exp_lines != last_sent_exp);
    const bool gain_changed = (gain_reg != last_sent_gain_reg);
    if (!exp_changed && !gain_changed) return;

    struct v4l2_ext_control ctrls[2] = {};
    uint32_t count = 0;
    if (exp_changed) {
      ctrls[count].id = V4L2_CID_EXPOSURE;
      ctrls[count].value = exp_lines;
      count++;
    }
    if (gain_changed) {
      ctrls[count].id = V4L2_CID_ANALOGUE_GAIN;
      ctrls[count].value = gain_reg;
      count++;
    }
    struct v4l2_ext_controls ext = {};
    ext.which = V4L2_CTRL_WHICH_CUR_VAL;
    ext.count = count;
    ext.controls = ctrls;
    if (HANDLE_EINTR(ioctl(sensor_fd, VIDIOC_S_EXT_CTRLS, &ext)) == 0) {
      if (exp_changed) last_sent_exp = exp_lines;
      if (gain_changed) last_sent_gain_reg = gain_reg;
      return;
    }

    if (exp_changed) {
      struct v4l2_control ctrl = {.id = V4L2_CID_EXPOSURE, .value = exp_lines};
      if (HANDLE_EINTR(ioctl(sensor_fd, VIDIOC_S_CTRL, &ctrl)) == 0) {
        last_sent_exp = exp_lines;
      }
    }
    if (gain_changed) {
      struct v4l2_control ctrl = {.id = V4L2_CID_ANALOGUE_GAIN, .value = gain_reg};
      if (HANDLE_EINTR(ioctl(sensor_fd, VIDIOC_S_CTRL, &ctrl)) == 0) {
        last_sent_gain_reg = gain_reg;
      }
    }
  }

  void update_exposure(float grey_frac) {
    const std::array<float, 3> target_grey_mins = {0.1f, 0.1f, 0.125f};
    const float dt = 0.05f;
    const float k_grey = (dt / 10.0f) / (1.0f + dt / 10.0f);
    const float k_ev = (dt / 0.05f) / (1.0f + dt / 0.05f);

    const float cur_ev_ = cur_ev[(frame_id - 1) % 3] * spec.ev_scale;
    const float new_target_grey = std::clamp(
      0.4f - 0.3f * std::log2(1.0f + spec.target_grey_factor * cur_ev_) / std::log2(6000.0f),
      target_grey_mins[cc.camera_num], 0.4f);
    const float target_grey = (1.0f - k_grey) * target_grey_fraction + k_grey * new_target_grey;

    float desired_ev = std::clamp(cur_ev_ / spec.ev_scale * target_grey / std::max(grey_frac, 1e-4f),
                                  spec.min_ev, spec.max_ev);
    const float k = (1.0f - k_ev) / 3.0f;
    desired_ev = k * (cur_ev[0] + cur_ev[1] + cur_ev[2]) + k_ev * desired_ev;

    bool enable_dc_gain = dc_gain_enabled;
    if (!enable_dc_gain && target_grey < spec.dc_gain_on_grey) {
      enable_dc_gain = true;
      dc_gain_weight = spec.dc_gain_min_weight;
    } else if (enable_dc_gain && target_grey > spec.dc_gain_off_grey) {
      enable_dc_gain = false;
      dc_gain_weight = spec.dc_gain_max_weight;
    }
    if (enable_dc_gain && dc_gain_weight < spec.dc_gain_max_weight) dc_gain_weight++;
    if (!enable_dc_gain && dc_gain_weight > spec.dc_gain_min_weight) dc_gain_weight--;

    int new_exp_g = gain_idx;
    int new_exp_t = exposure_time;
    std::string gain_bytes, time_bytes;
    if (env_ctrl_exp_from_params) {
      static Params params;
      gain_bytes = params.get("CameraDebugExpGain");
      time_bytes = params.get("CameraDebugExpTime");
    }

    if (!gain_bytes.empty() && !time_bytes.empty()) {
      new_exp_g = std::clamp(std::stoi(gain_bytes), spec.analog_gain_min_idx, spec.analog_gain_max_idx);
      new_exp_t = std::clamp(std::stoi(time_bytes), spec.exposure_time_min, spec.exposure_time_max);
      enable_dc_gain = false;
    } else {
      float best_score = 1e9f;
      int min_g = std::max(gain_idx - 1, spec.analog_gain_min_idx);
      int max_g = std::min(gain_idx + 1, spec.analog_gain_max_idx);
      for (int g = min_g; g <= max_g; g++) {
        float gain = kAnalogGains[g] * get_gain_factor();
        int t = std::clamp(static_cast<int>(std::round(desired_ev / gain)), spec.exposure_time_min, spec.exposure_time_max);
        if (g < spec.analog_gain_rec_idx && t > 20 && g < gain_idx) continue;

        float score = std::abs(desired_ev - (t * gain));
        float m = (g > spec.analog_gain_rec_idx) ? spec.analog_gain_cost_high : spec.analog_gain_cost_low;
        score += std::abs(g - spec.analog_gain_rec_idx) * m;
        score += ((1.0f - spec.analog_gain_cost_delta) +
                  spec.analog_gain_cost_delta * (g - spec.analog_gain_min_idx) /
                      static_cast<float>(spec.analog_gain_max_idx - spec.analog_gain_min_idx)) *
                 std::abs(g - gain_idx) * 3.0f;
        // Prefer clean OS04C10 analog gain before dragging road shutter past 8.33 ms (393 lines, 1/120 s).
        if (spec.is_os04c10 && cc.camera_num < 2 && t > 393) {
          const float over = static_cast<float>(t - 393);
          score += over * 0.55f + 0.002f * over * over;
        }
        if (score < best_score) {
          best_score = score;
          new_exp_t = t;
          new_exp_g = g;
        }
      }
    }

    measured_grey_fraction = grey_frac;
    target_grey_fraction = target_grey;
    gain_idx = new_exp_g;
    exposure_time = new_exp_t;
    dc_gain_enabled = enable_dc_gain;
    analog_gain_frac = kAnalogGains[gain_idx];
    cur_ev[frame_id % 3] = exposure_time * analog_gain_frac * get_gain_factor();

    apply_sensor_exposure(exposure_time, gain_idx);
  }

  void worker_loop(std::atomic<uint64_t> &base_sof_ns) {
    util::set_thread_name(util::string_format("camss-%d", cc.camera_num).c_str());
    // Move lightweight V4L2 poll threads (HW PIX, GPU ISP, and Cam 2 fallback) off Gold
    // cores 5-6 onto Silver cores 0-3 while keeping SCHED_FIFO 54 inherited from main().
    if (pipeline == ActivePipeline::HW_PIX || pipeline == ActivePipeline::GPU_ISP || cc.camera_num == 2) {
      util::set_core_affinity({0, 1, 2, 3});
    } else {
      util::set_core_affinity({cc.worker_core});
    }

    struct pollfd pfd = {.fd = video_fd, .events = POLLIN};
    while (!do_exit) {
      int ret = poll(&pfd, 1, 500);
      if (ret <= 0) {
        if (ret < 0 && errno != EINTR && errno != EAGAIN) {
          LOGE("cam %d: poll failed: %s", cc.camera_num, strerror(errno));
          break;
        }
        continue;
      }
      if (!(pfd.revents & POLLIN)) continue;
      dequeue_and_process(base_sof_ns);
    }
  }

  float run_cpu_debayer(const uint8_t *raw_ptr, VisionBuf *yuv_buf, int ae_max_bin) {
    if (cc.vignetting_correction && spec.is_os04c10 && vig_q10.empty()) {
      build_vignetting_table(vig_q10, out_w, out_h);
    }
    struct dma_buf_sync start_sync = {.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE};
    HANDLE_EINTR(ioctl(yuv_buf->fd, DMA_BUF_IOCTL_SYNC, &start_sync));

    uint32_t ae_hist[256] = {};
    uint32_t ae_total = 0;
    if (spec.is_os04c10) {
      debayer_os04c10_neon(raw_ptr, raw_bytesperline, yuv_buf->y, yuv_buf->uv, y_stride,
                           out_w, out_h, spec, vig_q10.empty() ? nullptr : vig_q10.data(),
                           ae_hist, &ae_total, ae_xywh);
    } else {
      debayer_ox03c10(raw_ptr, raw_bytesperline, yuv_buf->y, yuv_buf->uv, y_stride, out_w, out_h, spec);
    }
    const float grey_frac = (spec.is_os04c10 && ae_total > 0)
        ? grey_fraction_from_hist(ae_hist, ae_total, ae_max_bin)
        : compute_grey_fraction(yuv_buf->y, y_stride, out_w, out_h, ae_xywh, 4, 4, ae_max_bin);
    yuv_buf->set_frame_id(frame_id);
    yuv_buf->sync(VISIONBUF_SYNC_TO_DEVICE);
    return grey_frac;
  }

  bool dequeue_and_process(std::atomic<uint64_t> &base_sof_ns) {
    struct v4l2_plane planes[1] = {};
    struct v4l2_buffer buf = {};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    buf.memory = (pipeline == ActivePipeline::HW_PIX) ? V4L2_MEMORY_DMABUF : V4L2_MEMORY_MMAP;
    buf.length = 1;
    buf.m.planes = planes;

    if (HANDLE_EINTR(ioctl(video_fd, VIDIOC_DQBUF, &buf)) < 0) {
      if (errno != EAGAIN) {
        LOGE("cam %d: VIDIOC_DQBUF failed: %s", cc.camera_num, strerror(errno));
      }
      return false;
    }

    const uint64_t t_proc_start = nanos_since_boot();
    const uint64_t ts_eof = monotonic_to_boottime_ns(buf.timestamp);
    const uint64_t ts_sof = (ts_eof > spec.readout_time_ns) ? (ts_eof - spec.readout_time_ns) : ts_eof;

    uint64_t expected_base = 0;
    base_sof_ns.compare_exchange_strong(expected_base, ts_sof);
    const uint64_t base = base_sof_ns.load();
    const int64_t rel_ns = static_cast<int64_t>(ts_sof) - static_cast<int64_t>(base);
    const uint32_t synced_id = static_cast<uint32_t>(std::max<int64_t>(1, (rel_ns + 25000000LL) / 50000000LL + 1));
    frame_id = std::max(frame_id + 1, synced_id);
    request_id++;

    const int ae_max_bin = (cc.camera_num == 0) ? 210 : 255;
    VisionBuf *yuv_buf = nullptr;
    float grey_frac = 0.125f;

    if (pipeline == ActivePipeline::HW_PIX) {
      yuv_buf = vipc->get_buffer(cc.stream_type, static_cast<int>(buf.index));
      // Subsampled AE histogram on hardware-written Y plane (~0.05 ms, read-only sync).
      struct dma_buf_sync rd_start = {.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ};
      HANDLE_EINTR(ioctl(yuv_buf->fd, DMA_BUF_IOCTL_SYNC, &rd_start));
      const int x_skip = (ae_xywh.w >= 32) ? 8 : 4;
      const int y_skip = (ae_xywh.h >= 32) ? 8 : 4;
      grey_frac = compute_grey_fraction(yuv_buf->y, y_stride, out_w, out_h, ae_xywh, x_skip, y_skip, ae_max_bin);
      struct dma_buf_sync rd_end = {.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ};
      HANDLE_EINTR(ioctl(yuv_buf->fd, DMA_BUF_IOCTL_SYNC, &rd_end));
      write_frame_id_fast(yuv_buf, frame_id);
    } else {
      yuv_buf = vipc->get_buffer(cc.stream_type, vipc_buf_idx);
      vipc_buf_idx = (vipc_buf_idx + 1) % VIPC_BUFFER_COUNT;

      bool gpu_done = false;
      if (pipeline == ActivePipeline::GPU_ISP && gpu_isp && v4l_bufs[buf.index].dmabuf_fd >= 0) {
        GpuIspFrameParams gp;
        gp.raw_dmabuf_fd = v4l_bufs[buf.index].dmabuf_fd;
        gp.raw_width = spec.raw_width;
        gp.raw_height = spec.raw_height;
        gp.raw_stride = raw_bytesperline;
        gp.yuv_dmabuf_fd = yuv_buf->fd;
        gp.out_width = out_w;
        gp.out_height = out_h;
        gp.y_stride = y_stride;
        gp.uv_offset = uv_offset;
        gp.apply_vig = cc.vignetting_correction;
        gp.black_level = spec.black_level;
        std::memcpy(gp.ccm_rgb, spec.ccm_rgb, sizeof(gp.ccm_rgb));
        gp.ae_x0 = std::max(0, ae_xywh.x);
        gp.ae_y0 = std::max(0, ae_xywh.y);
        gp.ae_x1 = std::min(ae_xywh.x + ae_xywh.w, static_cast<int>(out_w));
        gp.ae_y1 = std::min(ae_xywh.y + ae_xywh.h, static_cast<int>(out_h));

        uint32_t ae_hist[256] = {};
        uint32_t ae_total = 0;
        if (gpu_isp->process_frame(gp, ae_hist, &ae_total)) {
          grey_frac = (ae_total > 0) ? grey_fraction_from_hist(ae_hist, ae_total, ae_max_bin) : 0.125f;
          // Zero full-buffer CPU DMA_BUF_IOCTL_SYNC on GPU-processed frames.
          write_frame_id_fast(yuv_buf, frame_id);
          gpu_done = true;
        } else {
          LOGW("cam %d: GPU ISP dispatch failed on frame %u, falling back to CPU NEON", cc.camera_num, frame_id);
        }
      }
      if (!gpu_done) {
        const uint8_t *raw_ptr = static_cast<const uint8_t *>(v4l_bufs[buf.index].addr);
        grey_frac = run_cpu_debayer(raw_ptr, yuv_buf, ae_max_bin);
      }
    }

    const float proc_time = (nanos_since_boot() - t_proc_start) * 1e-9f;

    VisionIpcBufExtra extra = {
      .frame_id = frame_id,
      .timestamp_sof = ts_sof,
      .timestamp_eof = ts_eof,
    };
    vipc->send(yuv_buf, &extra);

    MessageBuilder msg;
    auto framed = (msg.initEvent().*cc.init_camera_state)();
    framed.setFrameId(frame_id);
    framed.setRequestId(request_id);
    framed.setTimestampSof(ts_sof);
    framed.setTimestampEof(ts_eof);
    framed.setIntegLines(exposure_time);
    framed.setGain(analog_gain_frac * get_gain_factor());
    framed.setHighConversionGain(dc_gain_enabled);
    framed.setMeasuredGreyFraction(measured_grey_fraction);
    framed.setTargetGreyFraction(target_grey_fraction);
    framed.setProcessingTime(proc_time);
    const float ev = cur_ev[frame_id % 3];
    framed.setExposureValPercent(util::map_val(ev, spec.min_ev, spec.max_ev, 0.0f, 100.0f));
    framed.setSensor(spec.image_sensor);
    pm->send(cc.publish_name, msg);

    update_exposure(grey_frac);

    if (pipeline == ActivePipeline::HW_PIX) {
      if (!queue_pix_buffer(pix_next_q_idx)) {
        LOGE("cam %d: PIX VIDIOC_QBUF %u failed: %s", cc.camera_num, pix_next_q_idx, strerror(errno));
      }
      pix_next_q_idx = (pix_next_q_idx + 1) % pix_buf_count;
    } else {
      if (HANDLE_EINTR(ioctl(video_fd, VIDIOC_QBUF, &buf)) < 0) {
        LOGE("cam %d: VIDIOC_QBUF failed: %s", cc.camera_num, strerror(errno));
      }
    }

    if (env_debug_frames) {
      printf("cam %d [%s] frame_id=%u sof=%.2fms proc=%.2fms exp=%d gain=%.2f grey=%.3f\n",
             cc.camera_num, pipeline_name(pipeline), frame_id, ts_sof * 1e-6, proc_time * 1e3,
             exposure_time, analog_gain_frac, measured_grey_fraction);
      if (frame_id > 20) do_exit = true;
    }

    return true;
  }
};

}  // namespace

void camerad_thread() {
  const CamssMode mode = parse_camss_mode();
  VisionIpcServer v("camerad");

  MediaGraph graph;
  if (!graph.open_and_scan("/dev/media0")) {
    LOGE("failed to initialize /dev/media0");
    return;
  }
  graph.reset_mutable_links();

  // Keep CPU NEON road fallbacks off controls (core 4) and models (core 7): wide uses core 6, narrow uses core 5.
  // HW PIX, GPU ISP, and Cam 2 fallback run on Silver cores 0-3 (SCHED_FIFO 54).
  const std::array<CamssCameraConfig, NUM_CAMERAS> configs = {{
    {
      .camera_num = 0,
      .worker_core = 6,
      .stream_type = VISION_STREAM_WIDE_ROAD,
      .focal_len = 1.71f,
      .publish_name = "wideRoadCameraState",
      .init_camera_state = &cereal::Event::Builder::initWideRoadCameraState,
      .enabled = !getenv("DISABLE_WIDE_ROAD"),
      .vignetting_correction = false,
      .staggered_sof = false,
    },
    {
      .camera_num = 1,
      .worker_core = 5,
      .stream_type = VISION_STREAM_NARROW_ROAD,
      .focal_len = 8.0f,
      .publish_name = "narrowRoadCameraState",
      .init_camera_state = &cereal::Event::Builder::initNarrowRoadCameraState,
      .enabled = !getenv("DISABLE_ROAD"),
      .vignetting_correction = true,
      .staggered_sof = false,
    },
    {
      .camera_num = 2,
      .worker_core = 6,
      .stream_type = VISION_STREAM_CABIN,
      .focal_len = 1.71f,
      .publish_name = "cabinCameraState",
      .init_camera_state = &cereal::Event::Builder::initCabinCameraState,
      .enabled = !getenv("DISABLE_DRIVER"),
      .vignetting_correction = false,
      .staggered_sof = true,
    },
  }};

  // Destruction order matters: cams unregister from gpu_isp before gpu_isp destroys EGL context,
  // and VisionIpcServer v outlives both so VisionBuf DMA-BUF fds stay valid during teardown.
  std::unique_ptr<GpuIsp> gpu_isp;
  bool gpu_init_attempted = false;
  auto ensure_gpu_isp = [&]() -> GpuIsp * {
    if (!gpu_init_attempted) {
      gpu_init_attempted = true;
      auto isp = std::make_unique<GpuIsp>();
      if (isp->init()) {
        gpu_isp = std::move(isp);
      } else {
        LOGW("CAMSS: GPU ISP unavailable, falling back to CPU NEON");
      }
    }
    return gpu_isp.get();
  };

  std::vector<std::unique_ptr<CamssCamera>> cams;
  for (const auto &cfg : configs) {
    auto cam = std::make_unique<CamssCamera>(cfg);
    cam->init(graph, &v, mode, ensure_gpu_isp);
    cams.push_back(std::move(cam));
  }

  v.start_listener();

  // Start co-timed road cameras back-to-back, then stagger cabin by half a frame period.
  for (auto &cam : cams) {
    if (!cam->cc.staggered_sof) cam->start_stream();
  }
  usleep(25000);
  for (auto &cam : cams) {
    if (cam->cc.staggered_sof) cam->start_stream();
  }

  std::atomic<uint64_t> base_sof_ns{0};
  std::vector<std::thread> workers;
  bool any_gold_worker = false;
  std::string summary;
  for (auto &cam : cams) {
    if (cam->enabled && cam->streaming) {
      if (!summary.empty()) summary += ", ";
      summary += util::string_format("cam%d=%s", cam->cc.camera_num, pipeline_name(cam->pipeline));
      if (cam->pipeline == ActivePipeline::CPU_NEON && cam->cc.camera_num < 2) {
        any_gold_worker = true;
      }
      workers.emplace_back([&cam, &base_sof_ns]() { cam->worker_loop(base_sof_ns); });
    }
  }

  if (workers.empty()) {
    LOGE("no active CAMSS cameras");
    return;
  }

  if (!any_gold_worker) {
    util::set_core_affinity({0, 1, 2, 3});
  }

  LOGW("CAMSS camerad running (%zu threads: %s)", workers.size(), summary.c_str());
  for (auto &t : workers) {
    t.join();
  }
}
