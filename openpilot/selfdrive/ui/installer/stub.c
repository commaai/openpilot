// AGNOS setup only accepts ELF installers, so this runs the Python zipapp appended to it.
#include <stdio.h>
#include <unistd.h>

// Leave some extra space for the fork installer, which patches these in the built binary
#define PADDING "?                                                                "

int main(void) {
  static const char git_url[] = "https://github.com/commaai/openpilot.git" PADDING;
  static const char branch[] = BRANCH PADDING;

  // keep our path in the arguments, AGNOS kills old installers by it
  char path[4096];
  ssize_t len = readlink("/proc/self/exe", path, sizeof(path) - 1);
  if (len < 0) {
    perror("readlink");
    return 1;
  }
  path[len] = '\0';

  execlp("python3", "python3", "-I", path, git_url, branch,
#ifdef INTERNAL
         "--internal",
#endif
         (char *)NULL);
  perror("python3");
  return 1;
}
