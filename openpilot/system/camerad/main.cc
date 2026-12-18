#include "system/camerad/cameras/camera_common.h"

#include <cassert>
#include <cerrno>
#include <cstring>

#include "common/params.h"
#include "common/swaglog.h"
#include "common/util.h"

int main(int argc, char *argv[]) {
  // Run above ui (SCHED_FIFO 53 on Core 5) and plannerd/radard (SCHED_FIFO 51 on Core 6)
  // so CAMSS worker threads are never preempted and drop camera frames.
  int ret = util::set_realtime_priority(54);
  if (ret != 0) {
    const int err = errno;
    LOGW("failed to set realtime priority: %d (%s)", err, strerror(err));
    assert(Params().getBool("IsOffroad") || err == EPERM);
  }

  ret = util::set_core_affinity({6});
  assert(ret == 0 || Params().getBool("IsOffroad")); // failure ok while offroad due to offlining cores

  camerad_thread();
  return 0;
}
