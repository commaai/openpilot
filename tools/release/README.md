# openpilot releases

```
## release checklist

### Go to staging
- [ ] make a GitHub issue to track release with this checklist
- [ ] create release master branch
  - [ ] create a branch from upstream master named `zerotentwo` for release `v0.10.2`
  - [ ] revert risky commits (double check with autonomy team)
  - [ ] update `RELEASES.md` and rebuild `updater` with `tools/release/pack.sh` if needed
  - [ ] push the new branch and confirm CI passes
- [ ] push to staging:
  - [ ] make sure you are on the newly created release master branch (`zerotentwo`)
  - [ ] run `BRANCH=devel-staging tools/release/build_stripped.sh`. alfred will then automatically build staging on device, run `test_onroad` and update the staging branch
- [ ] bump version on master: `openpilot/common/version.h` and `RELEASES.md`
- [ ] post on Discord, tag `@release crew`

### Testing
Test on both comma 3X and comma four.

- [ ] updates
  - [ ] previous and 2+ releases back -> new release (AGNOS update and `initData.dirty == False`)
  - [ ] update keeps params, Wi-Fi, SSH keys, calibration, and pairing
  - [ ] new release -> recent releases
  - [ ] `master` / `nightly-dev` -> new release (dev params cleared, panda reflashed)
  - [ ] no network, flaky network, and power cut during install and update
- [ ] install
  - [ ] fresh install with `openpilot-test.comma.ai` and `installer.comma.ai` on current and previous AGNOS
  - [ ] build from source on current and previous AGNOS
  - [ ] flash with `flash.comma.ai` and `ultimate_provisioning` from several hosts and cables
  - [ ] drive on fresh install
  - [ ] uninstall / factory reset -> Wi-Fi in setup -> reinstall
- [ ] UI, on release and dev builds
  - [ ] update states, text, release notes, onboarding, and Target Branch / alpha toggles hidden
  - [ ] every setting kept across reboot and onroad
  - [ ] onroad UI, alerts, personality popups, and driver camera preview
  - [ ] UI diff against previous release (`openpilot/selfdrive/ui/tests/diff/`) and against its design
  - [ ] every string checked by a native speaker
  - [ ] every alert and value in every state, longest text, out of range values, and right-hand drive
  - [ ] new visuals read right at a glance by new users
  - [ ] every transition frame by frame, target frame rate on every screen and onroad over a full drive
  - [ ] fuzz taps, swipes, and background events on every screen: every tap lands on the element under it, lists of every length scroll right
  - [ ] every screen after boot, offline, and reopened from every path: no crash, flicker, or stale content
  - [ ] Wi-Fi join, forget, and switch quickly, status matches real connectivity
  - [ ] error, cancel, and back paths of every flow
  - [ ] every sound plays fully every time, in a quiet and loud cabin, mic doesn't clip
- [ ] build
  - [ ] `release-mici-staging` and `release-tizi-staging` match with models for both devices
  - [ ] release panda firmware (not `DEBUG`) flashes and matches signature
  - [ ] no submodules and no LFS files on any installable branch
  - [ ] `version.h`, `RELEASES.md`, and `initData.gitSrcCommit` match the release
  - [ ] every service and file logged at its expected rate and size with no gaps
  - [ ] new routes open in every log tool, old routes still parse
- [ ] hardware
  - [ ] [AGNOS release checklist](https://github.com/commaai/agnos-builder/blob/master/TESTING.md) passes on staging
  - [ ] `RELEASE=1 test_onroad.py` and non-debug device tests pass on staging
  - [ ] all managed processes stay up onroad and exit cleanly
  - [ ] fan follows temperature, auto-brightness, display sleep/wake, IR LED, and display test screens
  - [ ] ignition cycles back-to-back and after every off time, onroad within a fixed time
  - [ ] offroad sleep, low-voltage shutdown, idle power, and several nights parked in each car brand
  - [ ] thermal, memory on a long drive, and full disk (`deleter` keeps the current drive)
  - [ ] Wi-Fi weak and roaming while engaged, hotspot, eSIM on several carriers, SSH, and metered uploads
  - [ ] offline boot and drive, clock recovers
  - [ ] every hardware variant, sensor, accessory, and USB device, signals unchanged, peripherals updated from old firmware
  - [ ] sagging and noisy 12 V supply
- [ ] faults, at startup and mid-drive
  - [ ] crash and hang every process, including installer and updater
  - [ ] NaN from every model, transient errors, and loss and return of every sensor, bus, panda, GPU, modem, and network: alerts, falls back, recovers, on first load
  - [ ] device crash or power cut while engaged: no hard brake, no latched car fault
  - [ ] hundreds of cold starts with no fault or alert
  - [ ] every error in logs, `dmesg`, crash reports, and panda health explained
- [ ] soak
  - [ ] 24 h onroad and offroad with uploads, updates, and remote features running
  - [ ] hundreds of every transition and rare event under heavy disk writes: engage, restart, ignition, screen wake, camera switches, screens
  - [ ] memory, CPU of every process and the OS, file handles, IPC, loop time, and link errors stay flat
- [ ] replay, each metric within a fixed limit and no worse than previous release
  - [ ] model, DM, localization, learners, planner, and controls on every road situation, past bug reports, and a random sample
  - [ ] DM on every pose, clothing, held object, and car cabin at night
  - [ ] lane position, curve speed, stops, leads, lane changes, and launches vs the human driver
  - [ ] model inputs match training, on-device outputs, run time, and memory match after every dependency bump
  - [ ] every alert, detector, and derived flag: right timing and text, matches ground truth, no false positives
- [ ] drive
  - [ ] staging route (openpilot-long, stock-long, dashcam): cold boot to onroad, engage, override, calibration, DM, sound, valid GPS, cellular
  - [ ] every supported car and device, each metric within a fixed limit and no worse than previous release
  - [ ] disengagements, faults, and alerts by cause, car-side ones root-caused
  - [ ] speed vs set and road speed, tracking error, oscillation, jerk, and accel, actuators, gear, and rpm vs commanded and stock
  - [ ] steering at stops matches the human driver
  - [ ] learned parameters frozen in reverse, relearned after moving cars
  - [ ] every setting at its extremes: car does what the UI shows
  - [ ] engage at every speed and angle, right after a disengage, and behind a stopped lead: delivers what is commanded from the first frame, no car fault
  - [ ] restart every way with the car on, cause every car-side cancel: every disengagement shows why
  - [ ] comma connect pairing from every phone and browser, every upload option in any order, every remote feature from cold, offroad and while driving
  - [ ] check crashlogs, MTBF, routes, and car coverage, fault and alert rates per unit
  - [ ] every changed car's routes pass the new safety, every unrecognized firmware added
  - [ ] test new features and risky changes since previous release

### Go to release
- [ ] publish the blog post
- [ ] push staging to `release-mici` and `release-tizi`
- [ ] tag the release on the release master branch commit (`git_src_commit`): `git tag v0.X.X <commit-hash> && git push origin v0.X.X`
- [ ] create GitHub release
- [ ] final test install on `openpilot.comma.ai`
- [ ] update factory provisioning
- [ ] close out milestone and issue
- [ ] post on Discord, X, etc.
```
