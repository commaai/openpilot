#include <pthread.h>
#include <sched.h>

#include <string>
#include <vector>

#include "whisper.h"

#define EXPORT __attribute__((visibility("default")))

// the kernel doesn't move threads to the cores that it keeps isolated, they would all stay on one.
// so each of ggml's threads gets a core of its own, see --wrap in build.py
static std::vector<int> cores;
static size_t next_core = 0;

extern "C" {

int __real_pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*func)(void *), void *arg);

int __wrap_pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*func)(void *), void *arg) {
  int ret = __real_pthread_create(thread, attr, func, arg);
  if (ret == 0 && cores.size() > 1) {
    next_core = next_core % (cores.size() - 1) + 1;  // the first one is the caller's
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cores[next_core], &set);
    pthread_setaffinity_np(*thread, sizeof(set), &set);
  }
  return ret;
}

EXPORT void *voice_open(const char *model_path, const int *core_list, int n_cores) {
  cores.assign(core_list, core_list + n_cores);
  whisper_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
  whisper_context_params params = whisper_context_default_params();
  params.use_gpu = false;
  return whisper_init_from_file_with_params(model_path, params);
}

// 16 kHz mono sound. the text stays until the next call, nullptr is a failure
EXPORT const char *voice_text(void *ctx, const float *samples, int n_samples, int audio_ctx, const char *prompt) {
  static std::string text;
  auto *whisper = (whisper_context *)ctx;
  whisper_full_params params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
  params.n_threads = cores.size();
  params.audio_ctx = audio_ctx;
  params.initial_prompt = prompt;
  params.language = "en";
  params.no_context = true;
  params.no_timestamps = true;
  params.single_segment = true;
  params.suppress_nst = true;
  params.temperature_inc = 0;  // one try, no second guesses
  params.max_tokens = 48;
  params.print_progress = false;
  if (whisper_full(whisper, params, samples, n_samples) != 0) {
    return nullptr;
  }
  text.clear();
  for (int i = 0; i < whisper_full_n_segments(whisper); i++) {
    text += whisper_full_get_segment_text(whisper, i);
  }
  return text.c_str();
}

}
