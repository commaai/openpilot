#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <poll.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "system/loggerd/encoder/v4l_encoder.h"
#include "system/camerad/cameras/nv12_info.h"
#include "common/util.h"
#include "common/timing.h"

#ifdef __aarch64__
#include <arm_neon.h>
#endif
#include <linux/dma-buf.h>

#if __has_include(<media/msm_media_info.h>)
#include <media/msm_media_info.h>
#endif

// has to be in this order
#include <linux/v4l2-controls.h>
#include <linux/videodev2.h>
#ifndef V4L2_QCOM_BUF_FLAG_CODECCONFIG
#define V4L2_QCOM_BUF_FLAG_CODECCONFIG 0x00020000
#endif
#ifndef V4L2_QCOM_BUF_FLAG_EOS
#define V4L2_QCOM_BUF_FLAG_EOS 0x02000000
#endif

const int env_debug_encoder = (getenv("DEBUG_ENCODER") != NULL) ? atoi(getenv("DEBUG_ENCODER")) : 0;

static void downscale_nv12_2x(const VisionBuf *src, VisionBuf *dst) {
  const size_t dw = dst->width;
  const size_t dh = dst->height;
  const size_t s_stride = src->stride;
  const size_t d_stride = dst->stride;

  for (size_t y = 0; y < dh; y++) {
    const uint8_t *r0 = src->y + (y * 2) * s_stride;
    const uint8_t *r1 = src->y + (y * 2 + 1) * s_stride;
    uint8_t *out = dst->y + y * d_stride;
    size_t x = 0;
#ifdef __aarch64__
    for (; x + 16 <= dw; x += 16) {
      uint8x16x2_t a0 = vld2q_u8(r0 + x * 2);
      uint8x16x2_t a1 = vld2q_u8(r1 + x * 2);
      uint8x16_t h0 = vrhaddq_u8(a0.val[0], a0.val[1]);
      uint8x16_t h1 = vrhaddq_u8(a1.val[0], a1.val[1]);
      vst1q_u8(out + x, vrhaddq_u8(h0, h1));
    }
#endif
    for (; x < dw; x++) {
      out[x] = (uint8_t)((r0[x * 2] + r0[x * 2 + 1] + r1[x * 2] + r1[x * 2 + 1] + 2) >> 2);
    }
  }

  const size_t uv_h = dh / 2;
  for (size_t y = 0; y < uv_h; y++) {
    const uint8_t *r0 = src->uv + (y * 2) * s_stride;
    const uint8_t *r1 = src->uv + (y * 2 + 1) * s_stride;
    uint8_t *out = dst->uv + y * d_stride;
    size_t x = 0;
#ifdef __aarch64__
    for (; x + 32 <= dw; x += 32) {
      // Interleaved U,V pairs: vld4q_u8 reads 64 bytes -> 32 output bytes (16 U,V pairs).
      uint8x16x4_t p0 = vld4q_u8(r0 + x * 2);
      uint8x16x4_t p1 = vld4q_u8(r1 + x * 2);
      uint8x16_t u0 = vrhaddq_u8(p0.val[0], p0.val[2]);
      uint8x16_t v0 = vrhaddq_u8(p0.val[1], p0.val[3]);
      uint8x16_t u1 = vrhaddq_u8(p1.val[0], p1.val[2]);
      uint8x16_t v1 = vrhaddq_u8(p1.val[1], p1.val[3]);
      uint8x16x2_t uv_out = {{vrhaddq_u8(u0, u1), vrhaddq_u8(v0, v1)}};
      vst2q_u8(out + x, uv_out);
    }
#endif
    for (; x < dw; x += 2) {
      const size_t sx = x * 2;
      out[x] = (uint8_t)((r0[sx] + r0[sx + 2] + r1[sx] + r1[sx + 2] + 2) >> 2);
      out[x + 1] = (uint8_t)((r0[sx + 1] + r0[sx + 3] + r1[sx + 1] + r1[sx + 3] + 2) >> 2);
    }
  }
}

static bool extract_codec_header(const uint8_t *data, size_t size, bool is_hevc, std::vector<uint8_t> &out_hdr) {
  // Scan Annex-B start codes (00 00 00 01) for leading parameter set NALUs:
  // H.264: SPS (7), PPS (8); HEVC: VPS (32), SPS (33), PPS (34).
  size_t pos = 0;
  size_t hdr_end = 0;
  while (pos + 4 < size) {
    if (data[pos] == 0 && data[pos + 1] == 0 && data[pos + 2] == 0 && data[pos + 3] == 1) {
      size_t nalu_start = pos + 4;
      uint8_t hdr_byte = data[nalu_start];
      bool is_param = false;
      if (is_hevc) {
        uint8_t nalu_type = (hdr_byte >> 1) & 0x3f;
        is_param = (nalu_type == 32 || nalu_type == 33 || nalu_type == 34);
      } else {
        uint8_t nalu_type = hdr_byte & 0x1f;
        is_param = (nalu_type == 7 || nalu_type == 8);
      }
      if (!is_param) {
        break;
      }
      size_t next = nalu_start + 1;
      while (next + 4 <= size &&
             !(data[next] == 0 && data[next + 1] == 0 && data[next + 2] == 0 && data[next + 3] == 1)) {
        ++next;
      }
      if (next + 4 > size) next = size;
      hdr_end = next;
      pos = next;
    } else {
      break;
    }
  }
  if (hdr_end > 0) {
    out_hdr.assign(data, data + hdr_end);
    return true;
  }
  return false;
}

static bool dequeue_buffer(int fd, v4l2_buf_type buf_type, uint32_t memory,
                           unsigned int *index = NULL, unsigned int *bytesused = NULL,
                           unsigned int *flags = NULL, struct timeval *timestamp = NULL,
                           bool *epipe = NULL) {
  v4l2_plane plane = {};
  v4l2_buffer v4l_buf = {
    .type = buf_type,
    .memory = memory,
    .m = { .planes = &plane },
    .length = 1,
  };
  int ret = HANDLE_EINTR(ioctl(fd, VIDIOC_DQBUF, &v4l_buf));
  if (ret < 0) {
    if (errno == EPIPE) {
      if (epipe) *epipe = true;
      return false;
    }
    if (errno == EAGAIN) return false;
    LOGE("VIDIOC_DQBUF failed (type=%d errno=%d)", buf_type, errno);
    assert(false);
  }

  if (index) *index = v4l_buf.index;
  if (bytesused) *bytesused = v4l_buf.m.planes[0].bytesused;
  if (flags) *flags = v4l_buf.flags;
  if (timestamp) *timestamp = v4l_buf.timestamp;
  return true;
}

static void queue_input_buffer(int fd, uint32_t memory, unsigned int index, VisionBuf *buf, struct timeval timestamp = {}) {
  v4l2_plane plane = {};
  plane.bytesused = (uint32_t)buf->len;
  plane.length = (unsigned int)buf->len;
  if (memory == V4L2_MEMORY_DMABUF) {
    plane.m.fd = buf->fd;
  } else {
    plane.m.userptr = (unsigned long)buf->addr;
    plane.reserved[0] = (unsigned int)buf->fd;
  }

  v4l2_buffer v4l_buf = {
    .index = index,
    .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
    .flags = V4L2_BUF_FLAG_TIMESTAMP_COPY,
    .timestamp = timestamp,
    .memory = memory,
    .m = { .planes = &plane },
    .length = 1,
  };
  util::safe_ioctl(fd, VIDIOC_QBUF, &v4l_buf, "VIDIOC_QBUF OUTPUT failed");
}

static void queue_capture_buffer(int fd, uint32_t memory, unsigned int index, VisionBuf *buf, size_t mmap_len) {
  v4l2_plane plane = {};
  if (memory == V4L2_MEMORY_MMAP) {
    plane.length = (unsigned int)mmap_len;
  } else if (memory == V4L2_MEMORY_DMABUF) {
    plane.m.fd = buf->fd;
    plane.length = (unsigned int)buf->len;
  } else {
    plane.bytesused = (uint32_t)buf->len;
    plane.length = (unsigned int)buf->len;
    plane.m.userptr = (unsigned long)buf->addr;
    plane.reserved[0] = (unsigned int)buf->fd;
  }

  v4l2_buffer v4l_buf = {
    .index = index,
    .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
    .memory = memory,
    .m = { .planes = &plane },
    .length = 1,
  };
  util::safe_ioctl(fd, VIDIOC_QBUF, &v4l_buf, "VIDIOC_QBUF CAPTURE failed");
}

static void request_buffers(int fd, v4l2_buf_type buf_type, uint32_t memory, unsigned int count) {
  struct v4l2_requestbuffers reqbuf = {
    .count = count,
    .type = buf_type,
    .memory = memory,
  };
  util::safe_ioctl(fd, VIDIOC_REQBUFS, &reqbuf, "VIDIOC_REQBUFS failed");
}

static void try_set_ctrl(int fd, uint32_t id, int32_t value, bool required) {
  struct v4l2_control ctrl = { .id = id, .value = value };
  if (required) {
    util::safe_ioctl(fd, VIDIOC_S_CTRL, &ctrl, "VIDIOC_S_CTRL failed");
  } else if (HANDLE_EINTR(ioctl(fd, VIDIOC_S_CTRL, &ctrl)) < 0) {
    LOGW("Optional V4L2 ctrl 0x%x=%d not supported (errno=%d)", id, value, errno);
  }
}

void V4LEncoder::dequeue_handler(V4LEncoder *e) {
  std::string dequeue_thread_name = "dq-" + std::string(e->encoder_info.publish_name);
  util::set_thread_name(dequeue_thread_name.c_str());

  e->segment_num++;
  uint32_t idx = -1;
  bool exit = false;
  EncoderSettings enc_settings = e->encoder_info.get_settings(e->in_width);
  const bool is_hevc = enc_settings.encode_type == cereal::EncodeIndex::Type::FULL_H_E_V_C;

  struct pollfd pfds[2] = {};
  pfds[0].events = POLLIN | POLLRDNORM | POLLOUT | POLLWRNORM | POLLPRI;
  pfds[0].fd = e->fd;
  pfds[1].events = POLLIN;
  pfds[1].fd = e->wake_fd;
  const nfds_t nfds = (e->wake_fd >= 0) ? 2 : 1;

  kj::Array<capnp::byte> header;

  while (!exit) {
    if (e->is_venus && e->closing.load() && e->extras.empty()) {
      exit = true;
      break;
    }

    int rc = poll(pfds, nfds, e->closing.load() ? 20 : 1000);
    if (rc < 0) {
      if (errno != EINTR) {
        LOGE("poll failed (%d - %d)", rc, errno);
      }
      continue;
    } else if (rc == 0) {
      if (e->closing.load()) {
        exit = true;
        break;
      }
      LOGE("encoder dequeue poll timeout");
      continue;
    }

    if (nfds == 2 && (pfds[1].revents & POLLIN)) {
      uint64_t v = 0;
      ssize_t ignored = read(e->wake_fd, &v, sizeof(v));
      (void)ignored;
    }

    const short revents = pfds[0].revents;
    if (revents == 0) {
      continue;
    }

    if (revents & (POLLERR | POLLHUP | POLLNVAL)) {
      LOGE("encoder %s poll error revents=0x%x", e->encoder_info.publish_name, revents);
      exit = true;
      break;
    }

    if (revents & POLLPRI) {
      struct v4l2_event ev = {};
      if (HANDLE_EINTR(ioctl(e->fd, VIDIOC_DQEVENT, &ev)) == 0 && ev.type == V4L2_EVENT_EOS) {
        exit = true;
      }
    }

    if (env_debug_encoder >= 2) {
      printf("%20s poll %x at %.2f ms\n", e->encoder_info.publish_name, revents, millis_since_boot());
    }

    int frame_id = -1;
    if (revents & (POLLIN | POLLRDNORM)) {
      unsigned int bytesused = 0, flags = 0, index = 0;
      struct timeval timestamp = {};
      bool cap_epipe = false;
      if (dequeue_buffer(e->fd, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, e->mem_type_out,
                         &index, &bytesused, &flags, &timestamp, &cap_epipe)) {
        uint8_t *buf = nullptr;
        if (e->mem_type_out == V4L2_MEMORY_MMAP) {
          buf = (uint8_t *)e->mmap_out[index];
        } else {
          e->buf_out[index].sync(VISIONBUF_SYNC_FROM_DEVICE);
          buf = (uint8_t *)e->buf_out[index].addr;
        }
        int64_t ts = timestamp.tv_sec * 1000000LL + timestamp.tv_usec;

        const bool is_eos = ((flags & V4L2_QCOM_BUF_FLAG_EOS) != 0) ||
                            ((flags & V4L2_BUF_FLAG_LAST) != 0 && bytesused == 0);
        const bool is_last_with_data = ((flags & V4L2_BUF_FLAG_LAST) != 0 && bytesused > 0);

        if (is_eos) {
          exit = true;
        } else if (!e->is_venus && (flags & V4L2_QCOM_BUF_FLAG_CODECCONFIG)) {
          header = kj::heapArray<capnp::byte>(buf, bytesused);
          if (e->packet_callback) e->packet_callback(header.begin(), header.size(), ts, true, false);
        } else if (bytesused > 0) {
          uint8_t *payload_ptr = buf;
          unsigned int payload_len = bytesused;
          kj::Array<capnp::byte> aligned_payload;
          if (e->is_venus) {
            std::vector<uint8_t> extracted;
            if (extract_codec_header(buf, bytesused, is_hevc, extracted)) {
              const bool first_header = e->cached_header.empty();
              e->cached_header.assign(extracted.begin(), extracted.end());
              if (first_header && e->packet_callback) {
                e->packet_callback(e->cached_header.data(), e->cached_header.size(), ts, true, false);
              }
              if (payload_len > extracted.size()) {
                // capnp::referenceExternalData requires 8-byte pointer alignment.
                aligned_payload = kj::heapArray<capnp::byte>(buf + extracted.size(), bytesused - extracted.size());
                payload_ptr = aligned_payload.begin();
                payload_len = (unsigned int)aligned_payload.size();
              }
            }
          }
          if (!e->is_venus || !e->extras.empty()) {
            VisionIpcBufExtra extra = e->extras.pop();
            if (!e->is_venus) {
              assert(extra.timestamp_eof / 1000 == (uint64_t)ts);
            }
            frame_id = extra.frame_id;
            ++idx;
            kj::ArrayPtr<capnp::byte> hdr_ptr = e->is_venus
              ? kj::ArrayPtr<capnp::byte>(e->cached_header.data(), e->cached_header.size())
              : kj::ArrayPtr<capnp::byte>(header.begin(), header.size());
            if (e->packet_callback) {
              e->packet_callback(payload_ptr, payload_len, ts, false, (flags & V4L2_BUF_FLAG_KEYFRAME) != 0);
            } else {
              e->publisher_publish(e->segment_num, idx, extra, flags, hdr_ptr, kj::arrayPtr<capnp::byte>(payload_ptr, payload_len));
            }
          }
          if (is_last_with_data) {
            exit = true;
          }
        }

        if (env_debug_encoder) {
          printf("%20s got(%d) %6d bytes flags %8x idx %3d/%4d id %8d ts %ld lat %.2f ms (%lu frames free)\n",
                 e->encoder_info.publish_name, index, bytesused, flags, e->segment_num, idx, frame_id, ts,
                 millis_since_boot() - (ts / 1000.), e->free_buf_in.size());
        }

        // On mainline Venus keep all CAPTURE buffers queued across segment rollovers.
        if (e->is_venus || !exit) {
          queue_capture_buffer(e->fd, e->mem_type_out, index, &e->buf_out[index], e->mmap_out_len[index]);
        }
      } else if (cap_epipe) {
        exit = true;
      }
    }

    if (revents & (POLLOUT | POLLWRNORM)) {
      unsigned int index = 0;
      if (dequeue_buffer(e->fd, V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, e->mem_type_in, &index)) {
        VisionBuf *input_buf = e->input_bufs[index].exchange(nullptr);
        if (input_buf && e->input_done_callback) e->input_done_callback(input_buf);
        e->free_buf_in.push(index);
      }
    }
  }
}

static int open_v4l_encoder_device(struct v4l2_capability *out_cap) {
  // On mainline Linux qcom-venus, venus_enc and venus_dec are separate modules that
  // probe asynchronously, so video-index0 vs video-index1 can swap across boots.
  // Match explicitly by driver ("qcom-venus") + encoder bus_info/card instead of
  // hardcoding video-index1.
  const char *venus_candidates[] = {
    "/dev/v4l/by-path/platform-aa00000.video-codec-video-index0",
    "/dev/v4l/by-path/platform-aa00000.video-codec-video-index1",
    "/dev/v4l/by-path/platform-aa00000.video-codec-video-index2",
    "/dev/v4l/by-path/platform-aa00000.video-codec-video-index3",
  };
  for (const char *path : venus_candidates) {
    int cfd = HANDLE_EINTR(open(path, O_RDWR | O_NONBLOCK));
    if (cfd < 0) continue;
    struct v4l2_capability cap = {};
    if (HANDLE_EINTR(ioctl(cfd, VIDIOC_QUERYCAP, &cap)) == 0 &&
        strcmp((const char *)cap.driver, "qcom-venus") == 0 &&
        (strstr((const char *)cap.bus_info, ":enc") != nullptr ||
         strstr((const char *)cap.card, "encoder") != nullptr)) {
      if (out_cap) *out_cap = cap;
      LOGW("opened Venus encoder at %s (%s / %s)", path, cap.card, cap.bus_info);
      return cfd;
    }
    close(cfd);
  }

  for (int i = 0; i < 64; i++) {
    char path[32];
    snprintf(path, sizeof(path), "/dev/video%d", i);
    int cfd = HANDLE_EINTR(open(path, O_RDWR | O_NONBLOCK));
    if (cfd < 0) continue;
    struct v4l2_capability cap = {};
    if (HANDLE_EINTR(ioctl(cfd, VIDIOC_QUERYCAP, &cap)) == 0 &&
        strcmp((const char *)cap.driver, "qcom-venus") == 0 &&
        (strstr((const char *)cap.bus_info, ":enc") != nullptr ||
         strstr((const char *)cap.card, "encoder") != nullptr)) {
      if (out_cap) *out_cap = cap;
      LOGW("opened Venus encoder at %s (%s / %s)", path, cap.card, cap.bus_info);
      return cfd;
    }
    close(cfd);
  }

  // Downstream 4.9 msm_vidc fallback
  int cfd = HANDLE_EINTR(open("/dev/v4l/by-path/platform-aa00000.qcom_vidc-video-index1", O_RDWR | O_NONBLOCK));
  if (cfd >= 0 && out_cap) {
    util::safe_ioctl(cfd, VIDIOC_QUERYCAP, out_cap, "VIDIOC_QUERYCAP failed");
  }
  return cfd;
}

V4LEncoder::V4LEncoder(const EncoderInfo &encoder_info, int in_width, int in_height)
    : V4LEncoder(encoder_info, in_width, in_height, Options{}) {}

V4LEncoder::V4LEncoder(const EncoderInfo &encoder_info, int in_width, int in_height, Options options)
    : VideoEncoder(encoder_info, in_width, in_height), packet_callback(std::move(options.packet_callback)),
      input_done_callback(std::move(options.input_done_callback)) {
  struct v4l2_capability cap = {};
  fd = open_v4l_encoder_device(&cap);
  assert(fd >= 0);
  wake_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);

  LOGD("opened encoder device %s %s = %d", cap.driver, cap.card, fd);

  is_venus = (strcmp((const char *)cap.driver, "qcom-venus") == 0);
  if (!is_venus) {
    assert(strcmp((const char *)cap.driver, "msm_vidc_driver") == 0);
    assert(strcmp((const char *)cap.card, "msm_vidc_venc") == 0);
    mem_type_in = V4L2_MEMORY_USERPTR;
    mem_type_out = V4L2_MEMORY_USERPTR;
  } else {
    mem_type_in = V4L2_MEMORY_DMABUF;
    mem_type_out = V4L2_MEMORY_MMAP;
    // Mainline Venus has no HW downscaler; 2x NEON downscale qcamera-class streams to match qcamera bitrate targets.
    venus_downscale_2x = (encoder_info.frame_width > 0 && encoder_info.frame_width <= in_width / 2 &&
                          (in_width % 4) == 0 && (in_height % 4) == 0);
    out_width = venus_downscale_2x ? (in_width / 2) : in_width;
    out_height = venus_downscale_2x ? (in_height / 2) : in_height;
  }

  EncoderSettings encoder_settings = encoder_info.get_settings(in_width);
  gop_size = encoder_settings.gop_size;
  current_bitrate = encoder_settings.bitrate;
  bool is_h265 = encoder_settings.encode_type == cereal::EncodeIndex::Type::FULL_H_E_V_C;
  const int enc_width = is_venus ? out_width : in_width;
  const int enc_height = is_venus ? out_height : in_height;

  struct v4l2_format fmt_out = {};
  fmt_out.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
  fmt_out.fmt.pix_mp.width = (unsigned int)out_width;
  fmt_out.fmt.pix_mp.height = (unsigned int)out_height;
  fmt_out.fmt.pix_mp.pixelformat = is_h265 ? V4L2_PIX_FMT_HEVC : V4L2_PIX_FMT_H264;
  fmt_out.fmt.pix_mp.field = V4L2_FIELD_NONE;
  fmt_out.fmt.pix_mp.colorspace = V4L2_COLORSPACE_DEFAULT;
  fmt_out.fmt.pix_mp.num_planes = 1;
  if (is_venus) {
    // SDM845 Venus 5.2 firmware stalls capture output when default HD sizeimage (~811 KiB) is too small.
    fmt_out.fmt.pix_mp.plane_fmt[0].sizeimage = std::max<uint32_t>(2U * 1024 * 1024, (uint32_t)enc_width * (uint32_t)enc_height * 2U);
  }
  util::safe_ioctl(fd, VIDIOC_S_FMT, &fmt_out, "VIDIOC_S_FMT CAPTURE failed");

  v4l2_streamparm streamparm = {};
  streamparm.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
  streamparm.parm.output.timeperframe.numerator = 1;
  streamparm.parm.output.timeperframe.denominator = (unsigned int)encoder_info.fps;
  util::safe_ioctl(fd, VIDIOC_S_PARM, &streamparm, "VIDIOC_S_PARM failed");

  struct v4l2_format fmt_in = {};
  fmt_in.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
  fmt_in.fmt.pix_mp.width = (unsigned int)enc_width;
  fmt_in.fmt.pix_mp.height = (unsigned int)enc_height;
  fmt_in.fmt.pix_mp.pixelformat = is_venus ? V4L2_PIX_FMT_NV12 : options.input_format;
  fmt_in.fmt.pix_mp.field = V4L2_FIELD_NONE;
  fmt_in.fmt.pix_mp.colorspace = V4L2_COLORSPACE_470_SYSTEM_BG;
  fmt_in.fmt.pix_mp.num_planes = 1;
  util::safe_ioctl(fd, VIDIOC_S_FMT, &fmt_in, "VIDIOC_S_FMT OUTPUT failed");

  if (is_venus) {
    // Venus S_FMT aligns width/height to 128x32; set OUTPUT CROP back to active dimensions so padding is not encoded.
    struct v4l2_selection sel = {};
    sel.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
    sel.target = V4L2_SEL_TGT_CROP;
    sel.r.left = 0;
    sel.r.top = 0;
    sel.r.width = (unsigned int)enc_width;
    sel.r.height = (unsigned int)enc_height;
    util::safe_ioctl(fd, VIDIOC_S_SELECTION, &sel, "VIDIOC_S_SELECTION OUTPUT CROP failed");
  }

  LOGD("in buffer size %d (bpl=%d), out buffer size %d",
       fmt_in.fmt.pix_mp.plane_fmt[0].sizeimage,
       fmt_in.fmt.pix_mp.plane_fmt[0].bytesperline,
       fmt_out.fmt.pix_mp.plane_fmt[0].sizeimage);

  if (is_venus) {
    struct v4l2_event_subscription sub = { .type = V4L2_EVENT_EOS };
    HANDLE_EINTR(ioctl(fd, VIDIOC_SUBSCRIBE_EVENT, &sub));
    try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_BITRATE, encoder_settings.bitrate, false);
    try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_BITRATE_MODE, V4L2_MPEG_VIDEO_BITRATE_MODE_VBR, false);
    try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_GOP_SIZE, encoder_settings.gop_size, false);
    try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_B_FRAMES, encoder_settings.b_frames, false);
    try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_HEADER_MODE, V4L2_MPEG_VIDEO_HEADER_MODE_JOINED_WITH_1ST_FRAME, false);
    try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_PREPEND_SPSPPS_TO_IDR, 1, false);
    if (is_h265) {
      try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_HEVC_PROFILE, V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN, false);
      try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_HEVC_LEVEL, V4L2_MPEG_VIDEO_HEVC_LEVEL_5, false);
      try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_HEVC_MIN_QP, 16, false);
      try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_HEVC_MAX_QP, 34, false);
      try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_HEVC_I_FRAME_QP, 24, false);
      try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_HEVC_P_FRAME_QP, 26, false);
    } else {
      try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_H264_PROFILE, V4L2_MPEG_VIDEO_H264_PROFILE_HIGH, false);
      try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_H264_LEVEL, V4L2_MPEG_VIDEO_H264_LEVEL_4_2, false);
      try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_H264_ENTROPY_MODE, V4L2_MPEG_VIDEO_H264_ENTROPY_MODE_CABAC, false);
      try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_H264_MIN_QP, 16, false);
      try_set_ctrl(fd, V4L2_CID_MPEG_VIDEO_H264_MAX_QP, venus_downscale_2x ? 38 : 34, false);
    }
  } else {
#ifdef V4L2_CID_MPEG_VIDC_VIDEO_NUM_P_FRAMES
    struct v4l2_control ctrls[] = {
      { .id = V4L2_CID_MPEG_VIDEO_BITRATE, .value = encoder_settings.bitrate },
      { .id = V4L2_CID_MPEG_VIDC_VIDEO_NUM_P_FRAMES, .value = encoder_settings.gop_size - encoder_settings.b_frames - 1 },
      { .id = V4L2_CID_MPEG_VIDC_VIDEO_NUM_B_FRAMES, .value = encoder_settings.b_frames },
      { .id = V4L2_CID_MPEG_VIDEO_HEADER_MODE, .value = V4L2_MPEG_VIDEO_HEADER_MODE_SEPARATE },
      { .id = V4L2_CID_MPEG_VIDC_VIDEO_RATE_CONTROL, .value = V4L2_CID_MPEG_VIDC_VIDEO_RATE_CONTROL_VBR_CFR },
      { .id = V4L2_CID_MPEG_VIDC_VIDEO_PRIORITY, .value = V4L2_MPEG_VIDC_VIDEO_PRIORITY_REALTIME_DISABLE },
      { .id = V4L2_CID_MPEG_VIDC_VIDEO_IDR_PERIOD, .value = 1 },
    };
    for (auto ctrl : ctrls) util::safe_ioctl(fd, VIDIOC_S_CTRL, &ctrl, "VIDIOC_S_CTRL failed");
    if (options.max_performance) {
      struct v4l2_control ctrl = {
        .id = V4L2_CID_MPEG_VIDC_VIDEO_PRIORITY,
        .value = V4L2_MPEG_VIDC_VIDEO_PRIORITY_REALTIME_ENABLE,
      };
      util::safe_ioctl(fd, VIDIOC_S_CTRL, &ctrl, "VIDIOC_S_CTRL offline encode failed");
    }
    if (is_h265) {
      struct v4l2_control hctrls[] = {
        { .id = V4L2_CID_MPEG_VIDC_VIDEO_HEVC_PROFILE, .value = V4L2_MPEG_VIDC_VIDEO_HEVC_PROFILE_MAIN },
        { .id = V4L2_CID_MPEG_VIDC_VIDEO_HEVC_TIER_LEVEL, .value = V4L2_MPEG_VIDC_VIDEO_HEVC_LEVEL_HIGH_TIER_LEVEL_5 },
        { .id = V4L2_CID_MPEG_VIDC_VIDEO_VUI_TIMING_INFO, .value = V4L2_MPEG_VIDC_VIDEO_VUI_TIMING_INFO_ENABLED },
      };
      for (auto ctrl : hctrls) util::safe_ioctl(fd, VIDIOC_S_CTRL, &ctrl, "VIDIOC_S_CTRL failed");
    } else {
      struct v4l2_control hctrls[] = {
        { .id = V4L2_CID_MPEG_VIDEO_H264_PROFILE, .value = V4L2_MPEG_VIDEO_H264_PROFILE_HIGH },
        { .id = V4L2_CID_MPEG_VIDEO_H264_LEVEL, .value = encoder_info.is_live ? V4L2_MPEG_VIDEO_H264_LEVEL_3_1 : V4L2_MPEG_VIDEO_H264_LEVEL_UNKNOWN },
        { .id = V4L2_CID_MPEG_VIDEO_H264_ENTROPY_MODE, .value = V4L2_MPEG_VIDEO_H264_ENTROPY_MODE_CABAC },
        { .id = V4L2_CID_MPEG_VIDC_VIDEO_H264_CABAC_MODEL, .value = V4L2_CID_MPEG_VIDC_VIDEO_H264_CABAC_MODEL_0 },
        { .id = V4L2_CID_MPEG_VIDEO_H264_LOOP_FILTER_MODE, .value = V4L2_MPEG_VIDEO_H264_LOOP_FILTER_MODE_ENABLED },
        { .id = V4L2_CID_MPEG_VIDEO_H264_LOOP_FILTER_ALPHA, .value = 0 },
        { .id = V4L2_CID_MPEG_VIDEO_H264_LOOP_FILTER_BETA, .value = 0 },
        { .id = V4L2_CID_MPEG_VIDEO_MULTI_SLICE_MODE, .value = 0 },
      };
      for (auto ctrl : hctrls) util::safe_ioctl(fd, VIDIOC_S_CTRL, &ctrl, "VIDIOC_S_CTRL failed");
    }
#endif
  }

  request_buffers(fd, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, mem_type_out, BUF_OUT_COUNT);
  request_buffers(fd, V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, mem_type_in, BUF_IN_COUNT);

  // Map and queue capture buffers before STREAMON on mainline Venus
  for (unsigned int i = 0; i < BUF_OUT_COUNT; i++) {
    if (mem_type_out == V4L2_MEMORY_MMAP) {
      v4l2_plane qplane = {};
      v4l2_buffer qbuf = {
        .index = i,
        .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
        .memory = V4L2_MEMORY_MMAP,
        .m = { .planes = &qplane },
        .length = 1,
      };
      util::safe_ioctl(fd, VIDIOC_QUERYBUF, &qbuf, "VIDIOC_QUERYBUF CAPTURE failed");
      mmap_out_len[i] = qbuf.m.planes[0].length;
      mmap_out[i] = mmap(NULL, mmap_out_len[i], PROT_READ | PROT_WRITE, MAP_SHARED, fd, qbuf.m.planes[0].m.mem_offset);
      assert(mmap_out[i] != MAP_FAILED);
    } else {
      buf_out[i].allocate(fmt_out.fmt.pix_mp.plane_fmt[0].sizeimage);
    }
    queue_capture_buffer(fd, mem_type_out, i, &buf_out[i], mmap_out_len[i]);
  }

  v4l2_buf_type buf_type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
  util::safe_ioctl(fd, VIDIOC_STREAMON, &buf_type, "VIDIOC_STREAMON CAPTURE failed");
  buf_type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
  util::safe_ioctl(fd, VIDIOC_STREAMON, &buf_type, "VIDIOC_STREAMON OUTPUT failed");

  if (venus_downscale_2x) {
    auto [ds_stride, ds_y_h, ds_uv_h, ds_size] = get_nv12_info(out_width, out_height);
    const size_t ds_uv_off = static_cast<size_t>(ds_stride) * ds_y_h;
    for (unsigned int i = 0; i < BUF_IN_COUNT; i++) {
      downscale_in[i].allocate(ds_size);
      downscale_in[i].init_yuv(out_width, out_height, ds_stride, ds_uv_off);
      struct dma_buf_sync start_sync = {.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE};
      HANDLE_EINTR(ioctl(downscale_in[i].fd, DMA_BUF_IOCTL_SYNC, &start_sync));
      memset(downscale_in[i].y, 16, ds_uv_off);
      memset(downscale_in[i].uv, 128, static_cast<size_t>(ds_stride) * ds_uv_h);
      downscale_in[i].sync(VISIONBUF_SYNC_TO_DEVICE);
    }
  }

  for (unsigned int i = 0; i < BUF_IN_COUNT; i++) {
    free_buf_in.push(i);
  }
}

void V4LEncoder::encoder_open() {
  closing = false;
  if (wake_fd >= 0) {
    uint64_t dummy = 0;
    while (read(wake_fd, &dummy, sizeof(dummy)) > 0) {}
  }
  if (is_venus && segment_num >= 0) {
    // Force an IDR keyframe at the start of every rotated segment without stopping the Venus session.
    request_keyframe();
  }
  dequeue_handler_thread = std::thread(V4LEncoder::dequeue_handler, this);
  this->is_open = true;
  this->counter = 0;
}

int V4LEncoder::encode_frame(VisionBuf *buf, VisionIpcBufExtra *extra) {
  struct timeval timestamp {
    .tv_sec = (long)(extra->timestamp_eof / 1000000000),
    .tv_usec = (long)((extra->timestamp_eof / 1000) % 1000000),
  };

  int buffer_in = free_buf_in.pop();
  input_bufs[buffer_in].store(buf);

  VisionBuf *enc_buf = buf;
  if (venus_downscale_2x) {
    VisionBuf *dst = &downscale_in[buffer_in];
    struct dma_buf_sync start_sync = {.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE};
    HANDLE_EINTR(ioctl(dst->fd, DMA_BUF_IOCTL_SYNC, &start_sync));
    downscale_nv12_2x(buf, dst);
    enc_buf = dst;
  }

  extras.push(*extra);
  if (is_venus) {
    // Mainline Venus hardcodes HFI IDR period = 0 (only frame 0 is IDR); force true IDRs every GOP for random access.
    if (gop_size > 0 && counter > 0 && (counter % gop_size) == 0) {
      request_keyframe();
    }
    enc_buf->sync(VISIONBUF_SYNC_TO_DEVICE);
  }
  queue_input_buffer(fd, mem_type_in, buffer_in, enc_buf, timestamp);

  return this->counter++;
}

void V4LEncoder::encoder_close() {
  if (this->is_open) {
    for (int i = 0; i < BUF_IN_COUNT; i++) free_buf_in.pop();
    for (int i = 0; i < BUF_IN_COUNT; i++) free_buf_in.push(i);
    if (is_venus) {
      // SDM845 Venus 5.2 rejects V4L2_ENC_CMD_STOP's dummy 0xdeadb000 EOS buffer (HFI err 1001).
      // Drain remaining encoded frames cleanly while keeping the V4L2 session streaming.
      for (int wait_ms = 0; wait_ms < 500 && !extras.empty(); wait_ms += 1) {
        util::sleep_for(1);
      }
      closing = true;
      if (wake_fd >= 0) {
        uint64_t one = 1;
        ssize_t ignored = write(wake_fd, &one, sizeof(one));
        (void)ignored;
      }
      dequeue_handler_thread.join();
      while (!extras.empty()) extras.pop();
    } else {
      closing = true;
      struct v4l2_encoder_cmd encoder_cmd = { .cmd = V4L2_ENC_CMD_STOP };
      util::safe_ioctl(fd, VIDIOC_ENCODER_CMD, &encoder_cmd, "VIDIOC_ENCODER_CMD failed");
      dequeue_handler_thread.join();
      assert(extras.empty());
    }
  }
  this->is_open = false;
}

void V4LEncoder::set_bitrate(int bitrate) {
  if (bitrate == current_bitrate) return;
  if (bitrate <= 0) {
    LOGE("invalid livestream encoder bitrate %d", bitrate);
    return;
  }

  struct v4l2_control ctrl = {
    .id = V4L2_CID_MPEG_VIDEO_BITRATE,
    .value = bitrate,
  };

  if (util::safe_ioctl(fd, VIDIOC_S_CTRL, &ctrl) == -1) {
    LOGE("failed to update %s bitrate to %d", encoder_info.publish_name, bitrate);
    return;
  }
  current_bitrate = bitrate;
}

void V4LEncoder::request_keyframe() {
  struct v4l2_control ctrl = {};
  if (is_venus) {
    ctrl.id = V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME;
    ctrl.value = 1;
  } else {
#ifdef V4L2_CID_MPEG_VIDC_VIDEO_REQUEST_IFRAME
    ctrl.id = V4L2_CID_MPEG_VIDC_VIDEO_REQUEST_IFRAME;
    ctrl.value = 1;
#else
    ctrl.id = V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME;
    ctrl.value = 1;
#endif
  }

  if (util::safe_ioctl(fd, VIDIOC_S_CTRL, &ctrl) == -1) {
    LOGE("failed to request keyframe for %s", encoder_info.publish_name);
  }
}

V4LEncoder::~V4LEncoder() {
  encoder_close();
  v4l2_buf_type buf_type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
  util::safe_ioctl(fd, VIDIOC_STREAMOFF, &buf_type, "VIDIOC_STREAMOFF failed");
  request_buffers(fd, V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, mem_type_in, 0);
  buf_type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
  util::safe_ioctl(fd, VIDIOC_STREAMOFF, &buf_type, "VIDIOC_STREAMOFF failed");
  for (int i = 0; i < BUF_OUT_COUNT; i++) {
    if (mem_type_out == V4L2_MEMORY_MMAP) {
      if (mmap_out[i] && mmap_out[i] != MAP_FAILED) {
        munmap(mmap_out[i], mmap_out_len[i]);
        mmap_out[i] = nullptr;
      }
    } else if (buf_out[i].addr && buf_out[i].free() != 0) {
      LOGE("Failed to free buffer");
    }
  }
  request_buffers(fd, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, mem_type_out, 0);
  if (venus_downscale_2x) {
    for (unsigned int i = 0; i < BUF_IN_COUNT; i++) {
      if (downscale_in[i].addr) downscale_in[i].free();
    }
  }
  if (wake_fd >= 0) {
    close(wake_fd);
    wake_fd = -1;
  }
  close(fd);
}
