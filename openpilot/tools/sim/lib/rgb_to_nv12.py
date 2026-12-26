import ctypes
import os
import sys

import ffmpeg
import numpy as np

from openpilot.system.camerad.cameras.nv12_info import get_nv12_info


class RGBToNV12:
  """Reusable SIMD conversion; ctypes releases the GIL during sws_scale."""
  def __init__(self, width, height):
    self.width, self.height = width, height
    self.context = None
    avutil_name = "libavutil.59.dylib" if sys.platform == "darwin" else "libavutil.so.59"
    swscale_name = "libswscale.8.dylib" if sys.platform == "darwin" else "libswscale.so.8"
    avutil = ctypes.CDLL(os.path.join(ffmpeg.LIB_DIR, avutil_name))
    self.lib = ctypes.CDLL(os.path.join(ffmpeg.LIB_DIR, swscale_name))
    ptr = ctypes.POINTER(ctypes.c_uint8)
    self.data_type = ptr * 4
    self.strides_type = ctypes.c_int * 4
    avutil.av_get_pix_fmt.argtypes = [ctypes.c_char_p]
    avutil.av_get_pix_fmt.restype = ctypes.c_int
    self.lib.sws_getContext.argtypes = [ctypes.c_int] * 7 + [ctypes.c_void_p] * 3
    self.lib.sws_getContext.restype = ctypes.c_void_p
    self.lib.sws_scale.argtypes = [ctypes.c_void_p, ctypes.POINTER(ptr), ctypes.POINTER(ctypes.c_int),
                                  ctypes.c_int, ctypes.c_int, ctypes.POINTER(ptr), ctypes.POINTER(ctypes.c_int)]
    self.lib.sws_scale.restype = ctypes.c_int
    self.lib.sws_freeContext.argtypes = [ctypes.c_void_p]
    self.lib.sws_freeContext.restype = None
    # Bilinear chroma downsampling, BT.601 limited-range NV12.
    self.context = self.lib.sws_getContext(width, height, avutil.av_get_pix_fmt(b"rgb24"),
                                          width, height, avutil.av_get_pix_fmt(b"nv12"), 2, None, None, None)
    if not self.context:
      raise RuntimeError("Failed to initialize RGB to NV12 conversion")
    stride, y_height, _, size = get_nv12_info(width, height)
    self.output = np.zeros(size, dtype=np.uint8)
    address = self.output.ctypes.data
    self.dst = self.data_type(ctypes.cast(address, ptr), ctypes.cast(address + stride * y_height, ptr))
    self.dst_strides = self.strides_type(stride, stride)

  def convert(self, rgb):
    if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8 or not rgb.flags.c_contiguous:
      raise ValueError("Expected a contiguous RGB uint8 frame")
    src = self.data_type(rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
    src_strides = self.strides_type(self.width * 3)
    rows = self.lib.sws_scale(self.context, src, src_strides, 0, self.height, self.dst, self.dst_strides)
    if rows != self.height:
      raise RuntimeError(f"Incomplete RGB conversion: {rows} rows")
    return memoryview(self.output)

  def close(self):
    if self.context:
      self.lib.sws_freeContext(self.context)
      self.context = None

  def __del__(self):
    self.close()
