#include "system/camerad/cameras/gpu_isp.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
#include <fcntl.h>
#include <gbm.h>
#include <unistd.h>

#if __has_include(<drm/drm_fourcc.h>)
#include <drm/drm_fourcc.h>
#elif __has_include(<libdrm/drm_fourcc.h>)
#include <libdrm/drm_fourcc.h>
#endif

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common/swaglog.h"
#include "common/util.h"

#ifndef DRM_FORMAT_ABGR8888
#define DRM_FORMAT_ABGR8888 0x34324241U  // fourcc('A', 'B', '2', '4')
#endif
#ifndef DRM_FORMAT_MOD_LINEAR
#define DRM_FORMAT_MOD_LINEAR 0ULL
#endif
#ifndef EGL_PLATFORM_GBM_KHR
#define EGL_PLATFORM_GBM_KHR 0x31D7
#endif
#ifndef EGL_LINUX_DMA_BUF_EXT
#define EGL_LINUX_DMA_BUF_EXT 0x3270
#endif
#ifndef EGL_LINUX_DRM_FOURCC_EXT
#define EGL_LINUX_DRM_FOURCC_EXT 0x3271
#endif
#ifndef EGL_DMA_BUF_PLANE0_FD_EXT
#define EGL_DMA_BUF_PLANE0_FD_EXT 0x3272
#endif
#ifndef EGL_DMA_BUF_PLANE0_OFFSET_EXT
#define EGL_DMA_BUF_PLANE0_OFFSET_EXT 0x3273
#endif
#ifndef EGL_DMA_BUF_PLANE0_PITCH_EXT
#define EGL_DMA_BUF_PLANE0_PITCH_EXT 0x3274
#endif
#ifndef EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT
#define EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT 0x3443
#endif
#ifndef EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT
#define EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT 0x3444
#endif
#ifndef EGL_CONTEXT_PRIORITY_LEVEL_IMG
#define EGL_CONTEXT_PRIORITY_LEVEL_IMG 0x3100
#endif
#ifndef EGL_CONTEXT_PRIORITY_MEDIUM_IMG
#define EGL_CONTEXT_PRIORITY_MEDIUM_IMG 0x3102
#endif

namespace {

using PfnEglImageTargetTexStorageExt = void (*)(GLenum target, GLeglImageOES image, const GLint *attrib_list);

constexpr uint32_t kHistBins = 256;
constexpr uint64_t kGpuSyncTimeoutNs = 500000000ULL;  // 500 ms

// Single-pass fused OS04C10 SBGGR12P -> NV12 + AE histogram compute shader.
// 1 workgroup (16x8 = 128 threads) = 64x16 output pixels (128x32 raw pixels).
// 1 thread = 4x2 output pixels -> 3 coalesced 32-bit R32UI imageStores (y0, y1, uv).
const char *kOs04c10IspShaderSrc = R"GLSL(#version 310 es
precision highp float;
precision highp int;

layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(r32ui, binding = 0) readonly uniform highp uimage2D u_raw;
layout(r32ui, binding = 1) writeonly uniform highp uimage2D u_y_out;
layout(r32ui, binding = 2) writeonly uniform highp uimage2D u_uv_out;

layout(std430, binding = 0) buffer AeHistBuffer {
  uint g_hist[256];
};

uniform int u_out_w;
uniform int u_out_h;
uniform int u_raw_words;
uniform int u_apply_vig;
uniform int u_black_level;
uniform ivec3 u_ccm_r;
uniform ivec3 u_ccm_g;
uniform ivec3 u_ccm_b;
uniform int u_ae_x0;
uniform int u_ae_y0;
uniform int u_ae_x1;
uniform int u_ae_y1;
uniform uint u_gamma[64];
uniform float u_vig_lut[221];

// Packed half-res Bayer halo tile: (16 + 2) x (64 + 2) cells, stride 67 avoids
// even-row shared-memory bank collisions.
// s_bg: low16 = B, high16 = Gb; s_gr: low16 = Gr, high16 = R.
shared uint s_bg[18][67];
shared uint s_gr[18][67];
shared uint s_gamma[64];
shared uint s_hist[256];

mediump uint rhadd(mediump uint a, mediump uint b) {
  return (a + b + 1u) >> 1u;
}

mediump uint blend_3_1(mediump uint a, mediump uint b) {
  return rhadd(a, rhadd(a, b));
}

uint fetch_raw_word(int word_x, int raw_y) {
  return imageLoad(u_raw, ivec2(word_x, raw_y)).r;
}

uint unpack_24(uint packed24) {
  uint p0 = packed24 & 0xFFu;
  uint p1 = (packed24 >> 8u) & 0xFFu;
  uint p2 = (packed24 >> 16u) & 0xFFu;
  uint even_px = (p0 << 4u) | (p2 & 0x0Fu);
  uint odd_px = (p1 << 4u) | (p2 >> 4u);
  return even_px | (odd_px << 16u);
}

uint unpack_raw12_pair(int cx, int raw_y) {
  int byte_off = cx * 3;
  int word_x = byte_off >> 2;
  uint rem = uint(byte_off & 3);
  uint shift = rem * 8u;
  uint w0 = fetch_raw_word(word_x, raw_y);
  uint packed24 = w0 >> shift;
  if (rem >= 2u) {
    uint w1 = fetch_raw_word(min(word_x + 1, u_raw_words - 1), raw_y);
    packed24 |= (w1 << (32u - shift));
  }
  return unpack_24(packed24);
}

// Exact 64-segment piecewise-linear gamma LUT matching CPU NEON (zero SFU rcp).
mediump uint eval_gamma(int v) {
  uint e = s_gamma[v >> 6];
  mediump uint base64_r = e & 0xFFFFu;
  mediump uint diff = e >> 16u;
  mediump uint frac = uint(v & 63);
  return (base64_r + diff * frac) >> 6u;
}

void eval_pixel_regs(uint bg_l, uint bg_c, uint bg_r, uint bg_d, uint bg_dr,
                     uint gr_ul, uint gr_u, uint gr_l, uint gr_c, uint gr_r,
                     int ox, int oy,
                     out mediump uint r8, out mediump uint g8,
                     out mediump uint b8, out mediump uint y8) {
  // B channel: hot-pixel clamp + 3:1 directional Bayer blend (16-bit mediump ALU)
  mediump uint b00 = bg_c & 0xFFFFu;
  mediump uint b10 = bg_r & 0xFFFFu;
  mediump uint b01 = bg_d & 0xFFFFu;
  mediump uint b11 = bg_dr & 0xFFFFu;
  b00 = min(b00, max(max(b10, b01), b11) + 512u);
  mediump uint bu = blend_3_1(blend_3_1(b00, b10), blend_3_1(b01, b11));
  int b = max(int(bu) - u_black_level, 0);

  // R channel: hot-pixel clamp + 3:1 directional Bayer blend
  mediump uint r00 = gr_c >> 16u;
  mediump uint r10 = gr_l >> 16u;
  mediump uint r01 = gr_u >> 16u;
  mediump uint r11 = gr_ul >> 16u;
  r00 = min(r00, max(max(r10, r01), r11) + 512u);
  mediump uint ru = blend_3_1(blend_3_1(r00, r10), blend_3_1(r01, r11));
  int r = max(int(ru) - u_black_level, 0);

  // G channel: 6-tap neighborhood with sequential hot-pixel clamping
  mediump uint gb00 = bg_c >> 16u;
  mediump uint gb_l = bg_l >> 16u;
  mediump uint gb_d = bg_d >> 16u;
  mediump uint gr00 = gr_c & 0xFFFFu;
  mediump uint gr_rn = gr_r & 0xFFFFu;
  mediump uint gr_un = gr_u & 0xFFFFu;
  mediump uint ud = max(gr_un, gb_d);
  gb00 = min(gb00, max(max(gr00, gb_l), ud) + 384u);
  gr00 = min(gr00, max(max(gb00, gr_rn), ud) + 384u);
  mediump uint g_mid = rhadd(gb00, gr00);
  mediump uint g_ring = rhadd(rhadd(gb_l, gr_rn), rhadd(gr_un, gb_d));
  mediump uint gu = blend_3_1(g_mid, g_ring);
  int g = max(int(gu) - u_black_level, 0);

  // Optional 17x13 bilinear vignetting rolloff from uniform RAM (Cam 1 narrow)
  if (u_apply_vig != 0) {
    float fy = min(float(oy) / 104.0, 12.0);
    int r0 = min(11, int(fy));
    float wy = fy - float(r0);
    float fx = min(float(ox) / 104.0, 16.0);
    int c0 = min(15, int(fx));
    float wx = fx - float(c0);
    int base_idx = r0 * 17 + c0;
    float g00 = u_vig_lut[base_idx];
    float g01 = u_vig_lut[base_idx + 1];
    float g10 = u_vig_lut[base_idx + 17];
    float g11 = u_vig_lut[base_idx + 18];
    float gf = mix(mix(g00, g01, wx), mix(g10, g11, wx), wy);
    int vig_q10 = clamp(int(gf + 0.5), 0, 8191);
    r = min((r * vig_q10 + 512) >> 10, 4095);
    g = min((g * vig_q10 + 512) >> 10, 4095);
    b = min((b * vig_q10 + 512) >> 10, 4095);
  }

  // Exact Q7 signed 12-bit 3x3 CCM
  int rc = clamp((u_ccm_r.x * r + u_ccm_r.y * g + u_ccm_r.z * b + 64) >> 7, 0, 4095);
  int gc = clamp((u_ccm_g.x * r + u_ccm_g.y * g + u_ccm_g.z * b + 64) >> 7, 0, 4095);
  int bc = clamp((u_ccm_b.x * r + u_ccm_b.y * g + u_ccm_b.z * b + 64) >> 7, 0, 4095);

  // Exact 64-seg LUT gamma + BT.601 studio-swing Y (16-bit mediump ALU)
  r8 = eval_gamma(rc);
  g8 = eval_gamma(gc);
  b8 = eval_gamma(bc);
  y8 = 16u + ((66u * r8 + 130u * g8 + 26u * b8 + 128u) >> 8u);
}

void eval_row4(int base_sx, int sy, int ox0, int oy,
               out uint yw,
               inout mediump uint ra0, inout mediump uint ga0, inout mediump uint ba0,
               inout mediump uint ra1, inout mediump uint ga1, inout mediump uint ba1) {
  uint bg_l = s_bg[sy][base_sx - 1];
  uint bg_c = s_bg[sy][base_sx];
  uint bg_d = s_bg[sy + 1][base_sx];
  uint gr_l = s_gr[sy][base_sx - 1];
  uint gr_c = s_gr[sy][base_sx];
  uint gr_ul = s_gr[sy - 1][base_sx - 1];
  uint gr_u = s_gr[sy - 1][base_sx];

  mediump uint r8, g8, b8, y8;
  highp uint y0, y1, y2, y3;

  // k = 0
  uint bg_r = s_bg[sy][base_sx + 1];
  uint bg_dr = s_bg[sy + 1][base_sx + 1];
  uint gr_r = s_gr[sy][base_sx + 1];
  eval_pixel_regs(bg_l, bg_c, bg_r, bg_d, bg_dr, gr_ul, gr_u, gr_l, gr_c, gr_r, ox0, oy, r8, g8, b8, y8);
  y0 = uint(y8);
  ra0 += r8; ga0 += g8; ba0 += b8;

  // k = 1
  bg_l = bg_c; bg_c = bg_r; bg_d = bg_dr;
  gr_l = gr_c; gr_c = gr_r;
  gr_ul = gr_u; gr_u = s_gr[sy - 1][base_sx + 1];
  bg_r = s_bg[sy][base_sx + 2];
  bg_dr = s_bg[sy + 1][base_sx + 2];
  gr_r = s_gr[sy][base_sx + 2];
  eval_pixel_regs(bg_l, bg_c, bg_r, bg_d, bg_dr, gr_ul, gr_u, gr_l, gr_c, gr_r, ox0 + 1, oy, r8, g8, b8, y8);
  y1 = uint(y8);
  ra0 += r8; ga0 += g8; ba0 += b8;

  // k = 2
  bg_l = bg_c; bg_c = bg_r; bg_d = bg_dr;
  gr_l = gr_c; gr_c = gr_r;
  gr_ul = gr_u; gr_u = s_gr[sy - 1][base_sx + 2];
  bg_r = s_bg[sy][base_sx + 3];
  bg_dr = s_bg[sy + 1][base_sx + 3];
  gr_r = s_gr[sy][base_sx + 3];
  eval_pixel_regs(bg_l, bg_c, bg_r, bg_d, bg_dr, gr_ul, gr_u, gr_l, gr_c, gr_r, ox0 + 2, oy, r8, g8, b8, y8);
  y2 = uint(y8);
  ra1 += r8; ga1 += g8; ba1 += b8;

  // k = 3
  bg_l = bg_c; bg_c = bg_r; bg_d = bg_dr;
  gr_l = gr_c; gr_c = gr_r;
  gr_ul = gr_u; gr_u = s_gr[sy - 1][base_sx + 3];
  bg_r = s_bg[sy][base_sx + 4];
  bg_dr = s_bg[sy + 1][base_sx + 4];
  gr_r = s_gr[sy][base_sx + 4];
  eval_pixel_regs(bg_l, bg_c, bg_r, bg_d, bg_dr, gr_ul, gr_u, gr_l, gr_c, gr_r, ox0 + 3, oy, r8, g8, b8, y8);
  y3 = uint(y8);
  ra1 += r8; ga1 += g8; ba1 += b8;

  yw = y0 | (y1 << 8u) | (y2 << 16u) | (y3 << 24u);
}

void calc_uv_pair(mediump uint ra, mediump uint ga, mediump uint ba, out uint u8, out uint v8) {
  int du = -38 * int(ra) - 74 * int(ga) + 112 * int(ba);
  int dv = 112 * int(ra) - 94 * int(ga) - 18 * int(ba);
  u8 = uint(32768 + du + 128) >> 8u;
  v8 = uint(32768 + dv + 128) >> 8u;
}

void main() {
  uint lid = gl_LocalInvocationIndex;
  s_hist[lid] = 0u;
  s_hist[lid + 128u] = 0u;
  if (lid < 64u) {
    s_gamma[lid] = u_gamma[lid];
  }

  int wg_ox0 = int(gl_WorkGroupID.x) * 64;
  int wg_oy0 = int(gl_WorkGroupID.y) * 16;

  // Cooperatively unpack 36 raw rows x 16 interior 4-cell blocks (3 cached uint32
  // words -> 4 unpacked pairs each) into shared memory.
  for (uint idx = lid; idx < 36u * 16u; idx += 128u) {
    uint r_idx = idx >> 4u;
    uint g = idx & 15u;
    uint sy = r_idx >> 1u;
    int cy = clamp(wg_oy0 + int(sy) - 1, 0, u_out_h - 1);
    int raw_y = cy * 2 + int(r_idx & 1u);
    int cx0 = wg_ox0 + int(g << 2u);
    uint sx0 = 1u + (g << 2u);

    uint c0, c1, c2, c3;
    if (cx0 < u_out_w) {
      int wx = (cx0 * 3) >> 2;
      uint w0 = fetch_raw_word(wx, raw_y);
      uint w1 = fetch_raw_word(wx + 1, raw_y);
      uint w2 = fetch_raw_word(wx + 2, raw_y);
      c0 = unpack_24(w0);
      c1 = unpack_24((w0 >> 24u) | (w1 << 8u));
      c2 = unpack_24((w1 >> 16u) | (w2 << 16u));
      c3 = unpack_24(w2 >> 8u);
    } else {
      uint edge = unpack_raw12_pair(u_out_w - 1, raw_y);
      c0 = edge;
      c1 = edge;
      c2 = edge;
      c3 = edge;
    }

    if ((r_idx & 1u) == 0u) {
      s_bg[sy][sx0] = c0;
      s_bg[sy][sx0 + 1u] = c1;
      s_bg[sy][sx0 + 2u] = c2;
      s_bg[sy][sx0 + 3u] = c3;
    } else {
      s_gr[sy][sx0] = c0;
      s_gr[sy][sx0 + 1u] = c1;
      s_gr[sy][sx0 + 2u] = c2;
      s_gr[sy][sx0 + 3u] = c3;
    }
  }
  // Left (sx=0) and right (sx=65) 1-cell halo columns across all 36 raw rows.
  if (lid < 72u) {
    uint r_idx = lid >> 1u;
    uint is_right = lid & 1u;
    uint sy = r_idx >> 1u;
    int cy = clamp(wg_oy0 + int(sy) - 1, 0, u_out_h - 1);
    int raw_y = cy * 2 + int(r_idx & 1u);
    int cx = (is_right == 0u) ? max(wg_ox0 - 1, 0) : min(wg_ox0 + 64, u_out_w - 1);
    uint sx = (is_right == 0u) ? 0u : 65u;
    uint val = unpack_raw12_pair(cx, raw_y);
    if ((r_idx & 1u) == 0u) {
      s_bg[sy][sx] = val;
    } else {
      s_gr[sy][sx] = val;
    }
  }
  barrier();

  int tx = int(gl_GlobalInvocationID.x);
  int ty = int(gl_GlobalInvocationID.y);
  if (tx < (u_out_w >> 2) && ty < (u_out_h >> 1)) {
    int base_sx = int(gl_LocalInvocationID.x) * 4 + 1;
    int base_sy = int(gl_LocalInvocationID.y) * 2 + 1;
    int ox0 = tx * 4;
    int oy0 = ty * 2;

    uint yw0, yw1;
    mediump uint ra0 = 0u, ga0 = 0u, ba0 = 0u;
    mediump uint ra1 = 0u, ga1 = 0u, ba1 = 0u;

    eval_row4(base_sx, base_sy, ox0, oy0, yw0, ra0, ga0, ba0, ra1, ga1, ba1);
    eval_row4(base_sx, base_sy + 1, ox0, oy0 + 1, yw1, ra0, ga0, ba0, ra1, ga1, ba1);

    uint u0, v0, u1, v1;
    calc_uv_pair((ra0 + 2u) >> 2u, (ga0 + 2u) >> 2u, (ba0 + 2u) >> 2u, u0, v0);
    calc_uv_pair((ra1 + 2u) >> 2u, (ga1 + 2u) >> 2u, (ba1 + 2u) >> 2u, u1, v1);

    imageStore(u_y_out, ivec2(tx, oy0), uvec4(yw0, 0u, 0u, 0u));
    imageStore(u_y_out, ivec2(tx, oy0 + 1), uvec4(yw1, 0u, 0u, 0u));

    uint uvw = u0 | (v0 << 8u) | (u1 << 16u) | (v1 << 24u);
    imageStore(u_uv_out, ivec2(tx, ty), uvec4(uvw, 0u, 0u, 0u));

    if (u_ae_x0 < u_ae_x1 && u_ae_y0 < u_ae_y1) {
      int ae_k = u_ae_x0 & 3;
      int ax = ox0 + ae_k;
      if (ax >= u_ae_x0 && ax < u_ae_x1) {
        uint ae_shift = uint(ae_k) * 8u;
        if (oy0 >= u_ae_y0 && oy0 < u_ae_y1 && (((oy0 - u_ae_y0) & 3) == 0)) {
          atomicAdd(s_hist[(yw0 >> ae_shift) & 0xFFu], 1u);
        }
        int oy1 = oy0 + 1;
        if (oy1 >= u_ae_y0 && oy1 < u_ae_y1 && (((oy1 - u_ae_y0) & 3) == 0)) {
          atomicAdd(s_hist[(yw1 >> ae_shift) & 0xFFu], 1u);
        }
      }
    }
  }
  barrier();

  uint c0 = s_hist[lid];
  if (c0 != 0u) {
    atomicAdd(g_hist[lid], c0);
  }
  uint c1 = s_hist[lid + 128u];
  if (c1 != 0u) {
    atomicAdd(g_hist[lid + 128u], c1);
  }
}
)GLSL";

static bool has_extension(const char *ext_list, const char *name) {
  if (!ext_list || !name) return false;
  const size_t name_len = std::strlen(name);
  const char *p = ext_list;
  while ((p = std::strstr(p, name)) != nullptr) {
    const bool start_ok = (p == ext_list) || (p[-1] == ' ');
    const bool end_ok = (p[name_len] == '\0') || (p[name_len] == ' ');
    if (start_ok && end_ok) return true;
    p += name_len;
  }
  return false;
}

static void drain_gl_errors() {
  while (glGetError() != GL_NO_ERROR) {}
}

struct CachedV4lImage {
  EGLImageKHR img = EGL_NO_IMAGE_KHR;
  GLuint tex = 0;
  uint32_t stride = 0;
  uint32_t height = 0;
};

struct CachedVipcImage {
  EGLImageKHR y_img = EGL_NO_IMAGE_KHR;
  GLuint y_tex = 0;
  EGLImageKHR uv_img = EGL_NO_IMAGE_KHR;
  GLuint uv_tex = 0;
  uint32_t out_width = 0;
  uint32_t out_height = 0;
  uint32_t y_stride = 0;
  uint32_t uv_offset = 0;
};

}  // namespace

struct GpuIsp::Impl {
  std::string render_node_path;

  std::mutex submit_mu;
  std::mutex work_mu;
  std::condition_variable work_cv;
  std::condition_variable done_cv;

  std::thread worker;
  std::atomic<bool> ready{false};
  bool init_finished = false;
  bool stop = false;
  bool has_task = false;
  bool task_result = false;
  std::function<bool()> pending_task;

  // EGL / GBM / GLES state (owned exclusively by worker thread)
  int render_fd = -1;
  struct gbm_device *gbm_dev = nullptr;
  EGLDisplay display = EGL_NO_DISPLAY;
  EGLContext context = EGL_NO_CONTEXT;

  PFNEGLGETPLATFORMDISPLAYEXTPROC egl_get_platform_display = nullptr;
  PFNEGLCREATEIMAGEKHRPROC egl_create_image = nullptr;
  PFNEGLDESTROYIMAGEKHRPROC egl_destroy_image = nullptr;
  PFNGLEGLIMAGETARGETTEXTURE2DOESPROC gl_egl_image_target_tex2d = nullptr;
  PfnEglImageTargetTexStorageExt gl_egl_image_target_tex_storage = nullptr;
  bool has_dmabuf_modifiers = false;

  GLuint program = 0;
  GLuint hist_ssbo = 0;
  GLint loc_out_w = -1;
  GLint loc_out_h = -1;
  GLint loc_raw_words = -1;
  GLint loc_apply_vig = -1;
  GLint loc_black_level = -1;
  GLint loc_ccm_r = -1;
  GLint loc_ccm_g = -1;
  GLint loc_ccm_b = -1;
  GLint loc_ae_x0 = -1;
  GLint loc_ae_y0 = -1;
  GLint loc_ae_x1 = -1;
  GLint loc_ae_y1 = -1;

  std::unordered_map<int, CachedV4lImage> v4l_cache;
  std::unordered_map<int, CachedVipcImage> vipc_cache;

  bool init_on_gl_thread() {
    render_fd = HANDLE_EINTR(open(render_node_path.c_str(), O_RDWR | O_CLOEXEC));
    if (render_fd < 0) {
      LOGW("gpu_isp: failed to open %s: %s", render_node_path.c_str(), strerror(errno));
      return false;
    }

    gbm_dev = gbm_create_device(render_fd);
    if (!gbm_dev) {
      LOGW("gpu_isp: gbm_create_device failed on %s", render_node_path.c_str());
      return false;
    }

    const char *client_exts = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
    egl_get_platform_display = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
        eglGetProcAddress("eglGetPlatformDisplayEXT"));

    if (egl_get_platform_display && has_extension(client_exts, "EGL_KHR_platform_gbm")) {
      display = egl_get_platform_display(EGL_PLATFORM_GBM_KHR, gbm_dev, nullptr);
    } else {
      display = eglGetDisplay(reinterpret_cast<EGLNativeDisplayType>(gbm_dev));
    }
    if (display == EGL_NO_DISPLAY) {
      LOGW("gpu_isp: eglGetPlatformDisplay(GBM) failed (0x%x)", eglGetError());
      return false;
    }

    EGLint major = 0, minor = 0;
    if (!eglInitialize(display, &major, &minor)) {
      LOGW("gpu_isp: eglInitialize failed (0x%x)", eglGetError());
      display = EGL_NO_DISPLAY;
      return false;
    }

    const char *dpy_exts = eglQueryString(display, EGL_EXTENSIONS);
    if (!has_extension(dpy_exts, "EGL_EXT_image_dma_buf_import")) {
      LOGW("gpu_isp: missing EGL_EXT_image_dma_buf_import");
      return false;
    }
    if (!has_extension(dpy_exts, "EGL_KHR_surfaceless_context")) {
      LOGW("gpu_isp: missing EGL_KHR_surfaceless_context");
      return false;
    }
    has_dmabuf_modifiers = has_extension(dpy_exts, "EGL_EXT_image_dma_buf_import_modifiers");
    const bool has_ctx_priority = has_extension(dpy_exts, "EGL_IMG_context_priority");

    egl_create_image = reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(eglGetProcAddress("eglCreateImageKHR"));
    egl_destroy_image = reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(eglGetProcAddress("eglDestroyImageKHR"));
    gl_egl_image_target_tex2d = reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(
        eglGetProcAddress("glEGLImageTargetTexture2DOES"));
    gl_egl_image_target_tex_storage = reinterpret_cast<PfnEglImageTargetTexStorageExt>(
        eglGetProcAddress("glEGLImageTargetTexStorageEXT"));

    if (!egl_create_image || !egl_destroy_image || !gl_egl_image_target_tex2d) {
      LOGW("gpu_isp: missing EGLImage entry points");
      return false;
    }

    if (!eglBindAPI(EGL_OPENGL_ES_API)) {
      LOGW("gpu_isp: eglBindAPI(GLES) failed (0x%x)", eglGetError());
      return false;
    }

    const EGLint cfg_attribs[] = {
      EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
      EGL_NONE,
    };
    EGLConfig egl_cfg = nullptr;
    EGLint num_cfg = 0;
    if (!eglChooseConfig(display, cfg_attribs, &egl_cfg, 1, &num_cfg) || num_cfg < 1) {
      egl_cfg = EGL_NO_CONFIG_KHR;
    }

    std::vector<EGLint> ctx_attribs = {
      EGL_CONTEXT_MAJOR_VERSION_KHR, 3,
      EGL_CONTEXT_MINOR_VERSION_KHR, 1,
    };
    if (has_ctx_priority) {
      // Strictly below modeld HIGH priority so neural inference is never preempted.
      ctx_attribs.push_back(EGL_CONTEXT_PRIORITY_LEVEL_IMG);
      ctx_attribs.push_back(EGL_CONTEXT_PRIORITY_MEDIUM_IMG);
    }
    ctx_attribs.push_back(EGL_NONE);

    context = eglCreateContext(display, egl_cfg, EGL_NO_CONTEXT, ctx_attribs.data());
    if (context == EGL_NO_CONTEXT && has_ctx_priority) {
      const EGLint fallback_attribs[] = {
        EGL_CONTEXT_MAJOR_VERSION_KHR, 3,
        EGL_CONTEXT_MINOR_VERSION_KHR, 1,
        EGL_NONE,
      };
      context = eglCreateContext(display, egl_cfg, EGL_NO_CONTEXT, fallback_attribs);
    }
    if (context == EGL_NO_CONTEXT) {
      LOGW("gpu_isp: eglCreateContext(GLES 3.1) failed (0x%x)", eglGetError());
      return false;
    }

    if (!eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context)) {
      LOGW("gpu_isp: eglMakeCurrent(surfaceless) failed (0x%x)", eglGetError());
      return false;
    }

    const char *gl_exts = reinterpret_cast<const char *>(glGetString(GL_EXTENSIONS));
    if (!has_extension(gl_exts, "GL_OES_EGL_image")) {
      LOGW("gpu_isp: missing GL_OES_EGL_image");
      return false;
    }
    if (!has_extension(gl_exts, "GL_EXT_EGL_image_storage")) {
      gl_egl_image_target_tex_storage = nullptr;
    }

    if (!compile_shader_on_gl_thread()) {
      return false;
    }

    glGenBuffers(1, &hist_ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, hist_ssbo);
    const uint32_t zeros[kHistBins] = {};
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(zeros), zeros, GL_STREAM_READ);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    if (glGetError() != GL_NO_ERROR || hist_ssbo == 0) {
      LOGW("gpu_isp: failed to create AE histogram SSBO");
      return false;
    }

    const char *renderer = reinterpret_cast<const char *>(glGetString(GL_RENDERER));
    const char *version = reinterpret_cast<const char *>(glGetString(GL_VERSION));
    LOGW("gpu_isp: initialized headless GLES 3.1 compute ISP (%s | %s | prio=%s | tex_storage=%d)",
         renderer ? renderer : "unknown", version ? version : "unknown",
         has_ctx_priority ? "MEDIUM" : "default", gl_egl_image_target_tex_storage != nullptr);
    return true;
  }

  bool compile_shader_on_gl_thread() {
    drain_gl_errors();
    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    if (shader == 0) return false;

    glShaderSource(shader, 1, &kOs04c10IspShaderSrc, nullptr);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
      char log_buf[1024] = {};
      glGetShaderInfoLog(shader, sizeof(log_buf), nullptr, log_buf);
      LOGE("gpu_isp: compute shader compile failed: %s", log_buf);
      glDeleteShader(shader);
      return false;
    }

    program = glCreateProgram();
    glAttachShader(program, shader);
    glLinkProgram(program);
    glDeleteShader(shader);

    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
      char log_buf[1024] = {};
      glGetProgramInfoLog(program, sizeof(log_buf), nullptr, log_buf);
      LOGE("gpu_isp: compute program link failed: %s", log_buf);
      glDeleteProgram(program);
      program = 0;
      return false;
    }

    glUseProgram(program);
    loc_out_w = glGetUniformLocation(program, "u_out_w");
    loc_out_h = glGetUniformLocation(program, "u_out_h");
    loc_raw_words = glGetUniformLocation(program, "u_raw_words");
    loc_apply_vig = glGetUniformLocation(program, "u_apply_vig");
    loc_black_level = glGetUniformLocation(program, "u_black_level");
    loc_ccm_r = glGetUniformLocation(program, "u_ccm_r");
    loc_ccm_g = glGetUniformLocation(program, "u_ccm_g");
    loc_ccm_b = glGetUniformLocation(program, "u_ccm_b");
    loc_ae_x0 = glGetUniformLocation(program, "u_ae_x0");
    loc_ae_y0 = glGetUniformLocation(program, "u_ae_y0");
    loc_ae_x1 = glGetUniformLocation(program, "u_ae_x1");
    loc_ae_y1 = glGetUniformLocation(program, "u_ae_y1");

    // Upload exact 64-segment piecewise-linear gamma LUT once (256 bytes,
    // bit-exact with CPU NEON debayer_os04c10_neon_impl).
    GLuint gamma_packed[64];
    for (int k = 0; k < 64; k++) {
      float f0 = static_cast<float>(k) / 64.0f;
      float f1 = static_cast<float>(k + 1) / 64.0f;
      int y0 = static_cast<int>(((10.0f * f0) / (1.0f + 9.0f * f0)) * 255.0f + 0.5f);
      int y1 = static_cast<int>(((10.0f * f1) / (1.0f + 9.0f * f1)) * 255.0f + 0.5f);
      y0 = y0 < 0 ? 0 : (y0 > 255 ? 255 : y0);
      y1 = y1 < 0 ? 0 : (y1 > 255 ? 255 : y1);
      int diff = y1 > y0 ? (y1 - y0) : 0;
      gamma_packed[k] = static_cast<GLuint>((y0 << 6) + 32) | (static_cast<GLuint>(diff) << 16);
    }
    GLint loc_gamma = glGetUniformLocation(program, "u_gamma");
    if (loc_gamma >= 0) {
      glUniform1uiv(loc_gamma, 64, gamma_packed);
    }

    // Upload 17x13 OS04C10 vignetting LUT once into uniform RAM (884 bytes).
    float vig_floats[13 * 17];
    for (int i = 0; i < 13 * 17; i++) {
      vig_floats[i] = static_cast<float>(kOs04c10VigLut[i] & 0x1fffu);
    }
    GLint loc_vig = glGetUniformLocation(program, "u_vig_lut");
    if (loc_vig >= 0) {
      glUniform1fv(loc_vig, 13 * 17, vig_floats);
    }
    return glGetError() == GL_NO_ERROR;
  }

  bool import_dmabuf_texture_on_gl_thread(int dmabuf_fd, uint32_t width_u32, uint32_t height,
                                          uint32_t pitch, uint32_t offset,
                                          EGLImageKHR *out_img, GLuint *out_tex) {
    if (dmabuf_fd < 0 || width_u32 == 0 || height == 0 || (pitch % 64) != 0 || (offset % 64) != 0) {
      return false;
    }

    std::vector<EGLint> attribs = {
      EGL_WIDTH, static_cast<EGLint>(width_u32),
      EGL_HEIGHT, static_cast<EGLint>(height),
      EGL_LINUX_DRM_FOURCC_EXT, static_cast<EGLint>(DRM_FORMAT_ABGR8888),
      EGL_DMA_BUF_PLANE0_FD_EXT, dmabuf_fd,
      EGL_DMA_BUF_PLANE0_OFFSET_EXT, static_cast<EGLint>(offset),
      EGL_DMA_BUF_PLANE0_PITCH_EXT, static_cast<EGLint>(pitch),
    };
    if (has_dmabuf_modifiers) {
      attribs.push_back(EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT);
      attribs.push_back(static_cast<EGLint>(DRM_FORMAT_MOD_LINEAR & 0xffffffffULL));
      attribs.push_back(EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT);
      attribs.push_back(static_cast<EGLint>(DRM_FORMAT_MOD_LINEAR >> 32));
    }
    attribs.push_back(EGL_NONE);

    EGLImageKHR img = egl_create_image(display, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, nullptr, attribs.data());
    if (img == EGL_NO_IMAGE_KHR) {
      LOGW("gpu_isp: eglCreateImageKHR(fd=%d %ux%u pitch=%u off=%u) failed (0x%x)",
           dmabuf_fd, width_u32, height, pitch, offset, eglGetError());
      return false;
    }

    drain_gl_errors();
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);

    if (gl_egl_image_target_tex_storage) {
      gl_egl_image_target_tex_storage(GL_TEXTURE_2D, img, nullptr);
      if (glGetError() != GL_NO_ERROR) {
        drain_gl_errors();
        gl_egl_image_target_tex2d(GL_TEXTURE_2D, img);
      }
    } else {
      gl_egl_image_target_tex2d(GL_TEXTURE_2D, img);
    }

    GLenum gl_err = glGetError();
    glBindTexture(GL_TEXTURE_2D, 0);
    if (gl_err != GL_NO_ERROR) {
      LOGW("gpu_isp: EGLImage->GL_TEXTURE_2D failed (fd=%d gl_err=0x%x)", dmabuf_fd, gl_err);
      glDeleteTextures(1, &tex);
      egl_destroy_image(display, img);
      return false;
    }

    *out_img = img;
    *out_tex = tex;
    return true;
  }

  void destroy_v4l_entry_on_gl_thread(CachedV4lImage &entry) {
    if (entry.tex != 0) {
      glDeleteTextures(1, &entry.tex);
      entry.tex = 0;
    }
    if (entry.img != EGL_NO_IMAGE_KHR && egl_destroy_image && display != EGL_NO_DISPLAY) {
      egl_destroy_image(display, entry.img);
      entry.img = EGL_NO_IMAGE_KHR;
    }
  }

  void destroy_vipc_entry_on_gl_thread(CachedVipcImage &entry) {
    if (entry.y_tex != 0) {
      glDeleteTextures(1, &entry.y_tex);
      entry.y_tex = 0;
    }
    if (entry.uv_tex != 0) {
      glDeleteTextures(1, &entry.uv_tex);
      entry.uv_tex = 0;
    }
    if (egl_destroy_image && display != EGL_NO_DISPLAY) {
      if (entry.y_img != EGL_NO_IMAGE_KHR) {
        egl_destroy_image(display, entry.y_img);
        entry.y_img = EGL_NO_IMAGE_KHR;
      }
      if (entry.uv_img != EGL_NO_IMAGE_KHR) {
        egl_destroy_image(display, entry.uv_img);
        entry.uv_img = EGL_NO_IMAGE_KHR;
      }
    }
  }

  bool register_v4l_on_gl_thread(int dmabuf_fd, uint32_t raw_stride, uint32_t raw_height) {
    if (dmabuf_fd < 0 || (raw_stride % 64) != 0 || raw_height == 0) return false;
    auto it = v4l_cache.find(dmabuf_fd);
    if (it != v4l_cache.end()) {
      if (it->second.stride == raw_stride && it->second.height == raw_height) {
        return true;
      }
      destroy_v4l_entry_on_gl_thread(it->second);
      v4l_cache.erase(it);
    }

    CachedV4lImage entry;
    entry.stride = raw_stride;
    entry.height = raw_height;
    if (!import_dmabuf_texture_on_gl_thread(dmabuf_fd, raw_stride / 4, raw_height,
                                            raw_stride, 0, &entry.img, &entry.tex)) {
      return false;
    }
    v4l_cache.emplace(dmabuf_fd, entry);
    return true;
  }

  bool register_vipc_on_gl_thread(int dmabuf_fd, uint32_t out_width, uint32_t out_height,
                                  uint32_t y_stride, uint32_t uv_offset) {
    if (dmabuf_fd < 0 || (out_width % 4) != 0 || (out_height % 2) != 0 ||
        (y_stride % 64) != 0 || (uv_offset % 64) != 0) {
      return false;
    }
    auto it = vipc_cache.find(dmabuf_fd);
    if (it != vipc_cache.end()) {
      if (it->second.out_width == out_width && it->second.out_height == out_height &&
          it->second.y_stride == y_stride && it->second.uv_offset == uv_offset) {
        return true;
      }
      destroy_vipc_entry_on_gl_thread(it->second);
      vipc_cache.erase(it);
    }

    CachedVipcImage entry;
    entry.out_width = out_width;
    entry.out_height = out_height;
    entry.y_stride = y_stride;
    entry.uv_offset = uv_offset;

    const uint32_t width_u32 = out_width / 4;
    if (!import_dmabuf_texture_on_gl_thread(dmabuf_fd, width_u32, out_height,
                                            y_stride, 0, &entry.y_img, &entry.y_tex)) {
      return false;
    }
    if (!import_dmabuf_texture_on_gl_thread(dmabuf_fd, width_u32, out_height / 2,
                                            y_stride, uv_offset, &entry.uv_img, &entry.uv_tex)) {
      destroy_vipc_entry_on_gl_thread(entry);
      return false;
    }
    vipc_cache.emplace(dmabuf_fd, entry);
    return true;
  }

  bool process_on_gl_thread(const GpuIspFrameParams &params, uint32_t ae_hist[256], uint32_t *ae_total) {
    if (!GpuIsp::supports_geometry(params.raw_width, params.raw_height, params.raw_stride,
                                   params.out_width, params.out_height,
                                   params.y_stride, params.uv_offset)) {
      return false;
    }
    if (!register_v4l_on_gl_thread(params.raw_dmabuf_fd, params.raw_stride, params.raw_height)) {
      return false;
    }
    if (!register_vipc_on_gl_thread(params.yuv_dmabuf_fd, params.out_width, params.out_height,
                                    params.y_stride, params.uv_offset)) {
      return false;
    }

    const auto &raw_entry = v4l_cache.at(params.raw_dmabuf_fd);
    const auto &yuv_entry = vipc_cache.at(params.yuv_dmabuf_fd);

    drain_gl_errors();
    glUseProgram(program);

    // Zero 1 KB AE histogram SSBO before dispatch.
    static const uint32_t kZeroHist[kHistBins] = {};
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, hist_ssbo);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(kZeroHist), kZeroHist);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, hist_ssbo);

    // Bind zero-copy DMA-BUF images as GL_R32UI (direct raw uint32 load/store).
    glBindImageTexture(0, raw_entry.tex, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32UI);
    glBindImageTexture(1, yuv_entry.y_tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);
    glBindImageTexture(2, yuv_entry.uv_tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);

    glUniform1i(loc_out_w, static_cast<GLint>(params.out_width));
    glUniform1i(loc_out_h, static_cast<GLint>(params.out_height));
    glUniform1i(loc_raw_words, static_cast<GLint>(params.raw_stride / 4));
    glUniform1i(loc_apply_vig, params.apply_vig ? 1 : 0);
    glUniform1i(loc_black_level, static_cast<GLint>(params.black_level));
    glUniform3i(loc_ccm_r, params.ccm_rgb[0], params.ccm_rgb[1], params.ccm_rgb[2]);
    glUniform3i(loc_ccm_g, params.ccm_rgb[3], params.ccm_rgb[4], params.ccm_rgb[5]);
    glUniform3i(loc_ccm_b, params.ccm_rgb[6], params.ccm_rgb[7], params.ccm_rgb[8]);
    glUniform1i(loc_ae_x0, static_cast<GLint>(params.ae_x0));
    glUniform1i(loc_ae_y0, static_cast<GLint>(params.ae_y0));
    glUniform1i(loc_ae_x1, static_cast<GLint>(params.ae_x1));
    glUniform1i(loc_ae_y1, static_cast<GLint>(params.ae_y1));

    const GLuint tiles_x = params.out_width / 4;
    const GLuint tiles_y = params.out_height / 2;
    const GLuint wg_x = (tiles_x + 15) / 16;
    const GLuint wg_y = (tiles_y + 7) / 8;
    glDispatchCompute(wg_x, wg_y, 1);

    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                    GL_SHADER_STORAGE_BARRIER_BIT |
                    GL_BUFFER_UPDATE_BARRIER_BIT);

    GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (fence == nullptr) {
      LOGE("gpu_isp: glFenceSync failed (0x%x)", glGetError());
      return false;
    }

    GLenum wait_res = glClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, kGpuSyncTimeoutNs);
    glDeleteSync(fence);
    if (wait_res != GL_ALREADY_SIGNALED && wait_res != GL_CONDITION_SATISFIED) {
      LOGE("gpu_isp: glClientWaitSync timed out or failed (0x%x)", wait_res);
      return false;
    }

    if (ae_hist != nullptr) {
      const void *mapped = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0,
                                            kHistBins * sizeof(uint32_t), GL_MAP_READ_BIT);
      if (!mapped) {
        LOGE("gpu_isp: glMapBufferRange(hist) failed (0x%x)", glGetError());
        return false;
      }
      std::memcpy(ae_hist, mapped, kHistBins * sizeof(uint32_t));
      glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);

      if (ae_total != nullptr) {
        uint32_t sum = 0;
        for (uint32_t i = 0; i < kHistBins; i++) {
          sum += ae_hist[i];
        }
        *ae_total = sum;
      }
    }

    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
      LOGE("gpu_isp: GL error during dispatch (0x%x)", err);
      return false;
    }
    return true;
  }

  void cleanup_on_gl_thread() {
    for (auto &kv : v4l_cache) {
      destroy_v4l_entry_on_gl_thread(kv.second);
    }
    v4l_cache.clear();
    for (auto &kv : vipc_cache) {
      destroy_vipc_entry_on_gl_thread(kv.second);
    }
    vipc_cache.clear();

    if (hist_ssbo != 0) {
      glDeleteBuffers(1, &hist_ssbo);
      hist_ssbo = 0;
    }
    if (program != 0) {
      glDeleteProgram(program);
      program = 0;
    }
    if (display != EGL_NO_DISPLAY) {
      eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
      if (context != EGL_NO_CONTEXT) {
        eglDestroyContext(display, context);
        context = EGL_NO_CONTEXT;
      }
      eglTerminate(display);
      display = EGL_NO_DISPLAY;
    }
    if (gbm_dev) {
      gbm_device_destroy(gbm_dev);
      gbm_dev = nullptr;
    }
    if (render_fd >= 0) {
      close(render_fd);
      render_fd = -1;
    }
  }

  void worker_main() {
    util::set_thread_name("camss-gpu");
    // Pin GPU submission thread to Silver cores 0-3 (off Gold cores 5-6).
    util::set_core_affinity({0, 1, 2, 3});

    const bool ok = init_on_gl_thread();
    {
      std::lock_guard<std::mutex> lk(work_mu);
      ready.store(ok);
      init_finished = true;
    }
    done_cv.notify_all();

    if (!ok) {
      cleanup_on_gl_thread();
      return;
    }

    while (true) {
      std::function<bool()> task;
      {
        std::unique_lock<std::mutex> lk(work_mu);
        work_cv.wait(lk, [&]() { return stop || has_task; });
        if (stop && !has_task) break;
        task = std::move(pending_task);
      }

      const bool res = task ? task() : false;
      {
        std::lock_guard<std::mutex> lk(work_mu);
        task_result = res;
        has_task = false;
      }
      done_cv.notify_one();
    }

    cleanup_on_gl_thread();
  }

  bool submit(std::function<bool()> fn) {
    std::lock_guard<std::mutex> submit_lk(submit_mu);
    if (!ready.load()) return false;
    {
      std::lock_guard<std::mutex> lk(work_mu);
      if (stop) return false;
      pending_task = std::move(fn);
      has_task = true;
    }
    work_cv.notify_one();

    std::unique_lock<std::mutex> lk(work_mu);
    done_cv.wait(lk, [&]() { return !has_task; });
    return task_result;
  }
};

GpuIsp::GpuIsp() : impl_(std::make_unique<Impl>()) {}

GpuIsp::~GpuIsp() {
  shutdown();
}

bool GpuIsp::init(const char *render_node) {
  shutdown();
  impl_->render_node_path = render_node ? render_node : "/dev/dri/renderD128";
  impl_->init_finished = false;
  impl_->stop = false;
  impl_->has_task = false;
  impl_->ready.store(false);

  impl_->worker = std::thread([this]() { impl_->worker_main(); });
  {
    std::unique_lock<std::mutex> lk(impl_->work_mu);
    impl_->done_cv.wait(lk, [this]() { return impl_->init_finished; });
  }
  if (!impl_->ready.load()) {
    if (impl_->worker.joinable()) impl_->worker.join();
    return false;
  }
  return true;
}

void GpuIsp::shutdown() {
  std::lock_guard<std::mutex> submit_lk(impl_->submit_mu);
  impl_->ready.store(false);
  if (impl_->worker.joinable()) {
    {
      std::lock_guard<std::mutex> lk(impl_->work_mu);
      impl_->stop = true;
    }
    impl_->work_cv.notify_one();
    impl_->worker.join();
  }
}

bool GpuIsp::is_ready() const {
  return impl_->ready.load();
}

bool GpuIsp::supports_geometry(uint32_t raw_width, uint32_t raw_height, uint32_t raw_stride,
                               uint32_t out_width, uint32_t out_height,
                               uint32_t y_stride, uint32_t uv_offset) {
  if (out_width == 0 || out_height == 0) return false;
  if (raw_width != out_width * 2 || raw_height != out_height * 2) return false;
  if ((out_width % 4) != 0 || (out_height % 2) != 0) return false;
  // Adreno 6xx Freedreno linear pitchalign requires 64-byte alignment (fd6_layout.c).
  // OS04C10 raw_stride=4032 (63*64), y_stride=1408 (22*64), uv_offset=1081344 (16896*64) pass;
  // OX03C10 raw_stride=2896 (2896 % 64 == 16) cleanly returns false for CPU fallback.
  if ((raw_stride % 64) != 0 || raw_stride < (raw_width * 3u) / 2u) return false;
  if ((y_stride % 64) != 0 || y_stride < out_width) return false;
  if ((uv_offset % 64) != 0) return false;
  return true;
}

bool GpuIsp::register_v4l_buf(int dmabuf_fd, uint32_t raw_stride, uint32_t raw_height) {
  return impl_->submit([this, dmabuf_fd, raw_stride, raw_height]() {
    return impl_->register_v4l_on_gl_thread(dmabuf_fd, raw_stride, raw_height);
  });
}

void GpuIsp::unregister_v4l_buf(int dmabuf_fd) {
  if (dmabuf_fd < 0) return;
  impl_->submit([this, dmabuf_fd]() {
    auto it = impl_->v4l_cache.find(dmabuf_fd);
    if (it != impl_->v4l_cache.end()) {
      impl_->destroy_v4l_entry_on_gl_thread(it->second);
      impl_->v4l_cache.erase(it);
    }
    return true;
  });
}

bool GpuIsp::register_vipc_buf(int dmabuf_fd, uint32_t out_width, uint32_t out_height,
                               uint32_t y_stride, uint32_t uv_offset) {
  return impl_->submit([this, dmabuf_fd, out_width, out_height, y_stride, uv_offset]() {
    return impl_->register_vipc_on_gl_thread(dmabuf_fd, out_width, out_height, y_stride, uv_offset);
  });
}

void GpuIsp::unregister_vipc_buf(int dmabuf_fd) {
  if (dmabuf_fd < 0) return;
  impl_->submit([this, dmabuf_fd]() {
    auto it = impl_->vipc_cache.find(dmabuf_fd);
    if (it != impl_->vipc_cache.end()) {
      impl_->destroy_vipc_entry_on_gl_thread(it->second);
      impl_->vipc_cache.erase(it);
    }
    return true;
  });
}

bool GpuIsp::process_frame(const GpuIspFrameParams &params, uint32_t ae_hist[256], uint32_t *ae_total) {
  return impl_->submit([this, &params, ae_hist, ae_total]() {
    return impl_->process_on_gl_thread(params, ae_hist, ae_total);
  });
}
