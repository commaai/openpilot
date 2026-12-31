# openpilot releases

```
## release checklist

### Go to staging
- [ ] make a GitHub issue to track release with this checklist
- [ ] create release master branch
  - [ ] create a branch from upstream master named `zerotentwo` for release `v0.10.2`
  - [ ] revert risky commits (double check with autonomy team)
  - [ ] update `RELEASES.md` 
  - [ ] push the new branch and confirm CI passes
- [ ] push to staging:
  - [ ] make sure you are on the newly created release master branch (`zerotentwo`)
  - [ ] push it to `devel-staging`. alfred will then build the image on a device with `build_release.sh`, run `test_onroad`, publish it, and update the `staging` channel, for both devices
- [ ] bump version on master: `openpilot/common/version.h` and `RELEASES.md`
- [ ] post on Discord, tag `@release crew`

### Testing
Test on both comma 3X and comma four.

- [ ] updates
  - [ ] previous and 2+ releases back -> new release (`initData.dirty == False`)
  - [ ] update keeps params, Wi-Fi, SSH keys, calibration, and pairing (no re-onboarding)
  - [ ] new release -> recent releases
  - [ ] `master` / `nightly-dev` -> new release (dev params cleared, panda reflashed)
  - [ ] interrupted download / flaky network recovery (offline, stalled, power cut during install)
  - [ ] Target Branch change with update staged (no stale install, correct UI state)
- [ ] install
  - [ ] fresh install from setup (the default, a URL, and user/branch)
  - [ ] build the installers with `scons --installers` on a device, and put them on installer.comma.ai if they changed
  - [ ] flash with `flash.comma.ai` (`qdl.js`) and `ultimate_provisioning`
  - [ ] drive on fresh install
  - [ ] install a source branch from a fork, `git clone` to `/data/openpilot`, `op setup undo`
  - [ ] uninstall / factory reset -> Wi-Fi in setup -> reinstall
- [ ] UI
  - [ ] update states, text, release notes, onboarding, and Target Branch / alpha toggles hidden
  - [ ] offroad settings (review training guide, terms, Wi-Fi join/forget, GitHub SSH keys, alert dismiss/back, reset, reboot persistence)
  - [ ] onroad UI, alerts, personality popups, and driver camera preview
  - [ ] UI diff against previous release (`openpilot/selfdrive/ui/tests/diff/`) and translations (non-English layout)
  - [ ] translations reviewed (wording, every language)
  - [ ] UI fixes on both mici and tizi
  - [ ] edge cases (long text, out-of-range values, number formatting, right hand drive, emoji in Wi-Fi names)
  - [ ] toggle persistence (onroad/offroad, reboot)
  - [ ] open every screen (right after boot, hundreds of times, no crash or memory growth)
  - [ ] rapid repeated taps (Wi-Fi join/forget, toggles, correct final state)
  - [ ] state changes with screens open (network, update, alerts, going onroad from settings or keyboard)
  - [ ] random touch input (taps, swipes, multitouch, long press, screen edges, behind dialogs)
  - [ ] every error, cancel, and timeout path (shows a message, never hangs)
  - [ ] screen recording frame by frame (FPS, stale or flickering frames, animations)
  - [ ] sounds (not cut off) and microphone (no clipping)
  - [ ] UI changes match design (tested on a drive)
- [ ] build
  - [ ] `staging` has models for both devices
  - [ ] release panda firmware (not `DEBUG`) flashes and matches signature
  - [ ] `version.h`, `RELEASES.md`, and `initData.gitSrcCommit` match the release
  - [ ] log compatibility: new routes open in `LogReader` / comma connect, old routes still parse
  - [ ] all services logged at expected frequency (no gaps at segment boundaries, no keys or tokens in logs)
- [ ] hardware
  - [ ] [AGNOS release checklist](https://github.com/commaai/agnos-builder/blob/master/TESTING.md) passes on staging
  - [ ] `RELEASE=1 test_onroad.py` and non-debug device tests pass on staging
  - [ ] all managed processes stay up onroad
  - [ ] fan, auto-brightness, display sleep/wake, and IR LED
  - [ ] ignition cycles (quick back-to-back), offroad sleep, low-voltage shutdown, thermal, memory (long drive), full disk (`deleter`), and idle power
  - [ ] Wi-Fi, hotspot, eSIM, SSH, metered uploads, and offline boot/drive (clock recovery)
  - [ ] hundreds of cold boots (onroad in time, one route per ignition, low free memory)
  - [ ] display colors on every panel (boot, brightness changes)
  - [ ] chestnut and USB devices (unknown device, unplugged at boot, model load, and mid-drive, GPS and cellular unaffected)
  - [ ] weak cellular signal and roaming
  - [ ] after a multi-day park (weak car battery)
  - [ ] modem and GPS reset mid-drive (recover, no leak)
  - [ ] oldest supported hardware and AGNOS (build from source, panda and chestnut flashing)
- [ ] faults
  - [ ] crash or hang each process, panda, chestnut, and car ECU (startup and mid-drive, alert and fallback)
  - [ ] bad, late, or NaN inputs and corrupt params (recovers once cleared)
  - [ ] unplug device while engaged (car takes back control smoothly, no hard brake)
  - [ ] every alert (fires, text, priority, timing, both directions, multiple at once, torque and angle steering cars, no false alerts at any speed)
  - [ ] every disengage and startup blocked reason shown (including car cruise cancel)
  - [ ] every error in logs, `dmesg`, crashlogs, and `pandaStates` explained (including car faults)
- [ ] endurance
  - [ ] 24h onroad and offroad with uploads and updates (memory, CPU, open files, process count, and loop times don't grow, for all processes)
  - [ ] hundreds of onroad/offroad transitions and rare events under heavy disk writes
- [ ] replay
  - [ ] model, DM, planner, and controls replay on test routes and past issue routes (fixed limits, not only no worse than previous release)
  - [ ] test routes (rain, night, sun glare, faded lane lines, curves, intersections, stops, stopped and braking leads, leads turning off, speed bumps, unmarked roads, highway exits, lane splits and merges, lane changes, set speed above traffic)
  - [ ] DM edge cases (head pose, clothing, phone or cup in hand, night, car IR lights)
  - [ ] on-device model inputs, outputs, and execution time match training and PC
- [ ] drive
  - [ ] staging route (openpilot-long, stock-long, dashcam): cold boot to onroad, engage, override, calibration, DM, sound, valid GPS, cellular
  - [ ] comma connect: pairing, upload, dashcam clips, live camera (across segment rotation, slow network, major browsers, while driving, repeated upload requests)
  - [ ] check crashlogs, MTBF, routes, and car coverage (Car Unrecognized fingerprints, kernel panics)
  - [ ] per-car speed, steering, and actuator commands vs stock and human driver (starts, stops, set speed changes, left and right curves, gear and rpm)
  - [ ] fleet fault and disengage rates (per car and reason) vs previous release
  - [ ] engage at every speed (right after disengage, behind stopped lead, during alerts)
  - [ ] restart openpilot with the car on (no car fault)
  - [ ] `paramsd`, `torqued`, and `lagd` estimates correct (many routes, reverse, standstill, device moved between cars)
  - [ ] test new features and risky changes since previous release

### Go to release
- [ ] publish the blog post
- [ ] copy `staging/` to `release/` in the `manifests` branch and the store. it's the same image, so nothing gets rebuilt
- [ ] tag the release on the release master branch commit (`git_src_commit`): `git tag v0.X.X <commit-hash> && git push origin v0.X.X`
- [ ] create GitHub release
- [ ] final test install on `openpilot.comma.ai`
- [ ] update factory provisioning
- [ ] close out milestone and issue
- [ ] post on Discord, X, etc.
```

## how devices find a release

A device asks `API` in `updated.py` for its channel's manifest:

| | |
|---|---|
| request | `GET /v1/updates/release?device=mici&dongle_id=...`, there's no `dongle_id` in setup |
| response | the manifest, as it was uploaded to `manifests/release/mici.json` |

`update_api.py` is the API, and all it does is send that file. For a rollout, it can send the previous one to some of the devices.

- A device always installs what it's given, also if that's older. To roll back, upload the old manifest again.
- `MIRROR` is the `manifests` branch. It's only for when the API is gone for good, like if we lose the domain: devices start using it after a week without the API. It doesn't have to follow rollouts, but setup also uses it when the API is down.

## the launch pad

It's how devices with an old AGNOS get to all of this, back to AGNOS 8. The old updater and installers get openpilot from git, so that's where it is: it's the only commit in `release-tizi`, `release-mici` and their staging branches, and those can never be deleted.

It's one program with everything it needs, down to libc: AGNOS's setup screens, the updater, `networkd` and `abctl`. It installs the newest release in the other slot, so it doesn't have to change for new releases. After that, `launch_openpilot.sh` in the new slot deletes it.

```
tools/release/launchpad/build.sh OUT release agnos-builder/userspace/root/usr/sbin/abctl
```

`release3` stays like it is. It's also for the comma three, and it moves the comma 3X to `release-tizi`.
