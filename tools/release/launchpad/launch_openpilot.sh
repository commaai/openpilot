#!/usr/bin/env bash
# The way from the old updater to this one. Old devices get this from git, as their release branch or from an installer,
# and it installs the current release in the other slot. build.sh makes it, and it has to work on every AGNOS since 8.
# If the new slot doesn't boot, the bootloader goes back to this one, which tries again.

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null && pwd )"

# everything here is our own, AGNOS's can be too old
export ABCTL="$DIR/abctl"  # and losing power while switching slots is fine with this one
export SSL_CERT_FILE="$DIR/app/certifi/cacert.pem"

sudo "$ABCTL" --set_success
rm -f /data/params/d/UpdaterTargetBranch  # the branches had other names, it's the one in app/build.json now

# AGNOS had this before 14, and only one program can use the screen
if systemctl is-active --quiet weston; then
  sudo systemctl stop weston-ready weston
fi

# Wi-Fi that's already set up connects by itself. AGNOS's NetworkManager also does cellular, so only replace it if
# that doesn't work. the UI needs networkd to connect to something new, and later versions of AGNOS already have it
(
  while [ "$SECONDS" -lt 45 ]; do  # Wi-Fi can take 40 seconds to show up after booting
    if [ -S /run/networkd/socket ]; then exit; fi
    # a certificate isn't valid until the clock is set, that's a bit after connecting. a login page doesn't have this
    if curl -sk --max-time 3 https://github.com/robots.txt | grep -qi user-agent; then exit; fi
    sleep 1
  done
  exec sudo "$DIR/app/networkd"
) < /dev/null &

# it shows its errors and lets them try again, and reboots when it's done
while true; do
  "$DIR/app/setup" "$DIR/app"
  sleep 1
done
