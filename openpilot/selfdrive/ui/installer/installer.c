// Setup downloads this, and AGNOS runs it. An installer can be any ELF. It has to
//  - put openpilot in the other slot and make that the active one. AGNOS reboots when this exits with 0
//  - or exit with something else. That's back to setup, which shows what's in /tmp/installer_error
// This one uses the updater that AGNOS already has.
#include <unistd.h>

// installer.comma.ai changes these for forks, that's what the extra space is for
#define SPACE "?                                                                "
static volatile char url[] = "https://github.com/commaai/openpilot.git" SPACE;
static volatile char branch[] = BRANCH SPACE;

static char *cut(volatile char *s) {
  char *start = (char *)s;
  while (*s != '?') s++;
  *s = '\0';
  return start;
}

int main(void) {
  execl(SETUP, SETUP, "install", cut(url), cut(branch), (char *)NULL);
  return 1;
}
