#include <assert.h>
#include <errno.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <fcntl.h>
#include <unistd.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>

#include "msgq/visionipc/visionbuf.h"

// keep trying if x gets interrupted by a signal
#define HANDLE_EINTR(x)                                       \
  ({                                                          \
    decltype(x) ret;                                          \
    int try_cnt = 0;                                          \
    do {                                                      \
      ret = (x);                                              \
    } while (ret == -1 && errno == EINTR && try_cnt++ < 100); \
    ret;                                                      \
  })

struct HeapFileHandle {
  HeapFileHandle() {
    fd = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
    assert(fd >= 0);
  }
  ~HeapFileHandle() {
    close(fd);
  }
  int fd = -1;
};

static int heap_fd() {
  static HeapFileHandle fh;
  return fh.fd;
}

void VisionBuf::allocate(size_t length) {
  struct dma_heap_allocation_data alloc = {0};
  alloc.len = length + sizeof(uint64_t);
  alloc.fd_flags = O_RDWR | O_CLOEXEC;

  int err = HANDLE_EINTR(ioctl(heap_fd(), DMA_HEAP_IOCTL_ALLOC, &alloc));
  assert(err == 0);

  this->len = length;
  this->mmap_len = alloc.len;
  this->fd = alloc.fd;
  this->import();
}

void VisionBuf::import(){
  assert(this->fd >= 0);
  this->addr = mmap(NULL, this->mmap_len, PROT_READ | PROT_WRITE, MAP_SHARED, this->fd, 0);
  assert(this->addr != MAP_FAILED);

  this->frame_id = (uint64_t*)((uint8_t*)this->addr + this->len);
}

void VisionBuf::init_yuv(size_t init_width, size_t init_height, size_t init_stride, size_t init_uv_offset){
  this->width = init_width;
  this->height = init_height;
  this->stride = init_stride;
  this->uv_offset = init_uv_offset;

  this->y = (uint8_t *)this->addr;
  this->uv = this->y + this->uv_offset;
}

int VisionBuf::sync(int dir) {
  // like ION: FROM_DEVICE invalidates the CPU's caches, TO_DEVICE cleans them
  assert(dir == VISIONBUF_SYNC_FROM_DEVICE || dir == VISIONBUF_SYNC_TO_DEVICE);
  struct dma_buf_sync sync_data = {0};
  sync_data.flags = (dir == VISIONBUF_SYNC_FROM_DEVICE) ? (DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) : (DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
  return HANDLE_EINTR(ioctl(this->fd, DMA_BUF_IOCTL_SYNC, &sync_data));
}

int VisionBuf::free() {
  int err = munmap(this->addr, this->mmap_len);
  if (err != 0) return err;

  return close(this->fd);
}

uint64_t VisionBuf::get_frame_id() {
  return *frame_id;
}

void VisionBuf::set_frame_id(uint64_t id) {
  *frame_id = id;
#ifdef __aarch64__
  // ION's invalidate stops before the frame id, but a DMA-BUF sync covers the whole buffer and could discard it,
  // so write it back now
  asm volatile("dc cvac, %0\n dsb sy" : : "r"(frame_id) : "memory");
#endif
}
