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
  - [ ] update keeps params, Wi-Fi, SSH keys, calibration, and pairing (no re-onboarding)
  - [ ] new release -> recent releases
  - [ ] `master` / `nightly-dev` -> new release (dev params cleared, panda reflashed)
  - [ ] interrupted download / flaky network recovery (offline, stalled, power cut during install)
  - [ ] staged update whose branch changes before reboot (no stale install, UI shows true state)
- [ ] install
  - [ ] fresh install with `openpilot-test.comma.ai` and `installer.comma.ai` (current and previous AGNOS, updater UI and keyboard)
  - [ ] flash with `flash.comma.ai` (`qdl.js`) and `ultimate_provisioning`
  - [ ] drive on fresh install
  - [ ] uninstall / factory reset -> Wi-Fi in setup -> reinstall
- [ ] UI
  - [ ] update states, text, release notes, onboarding, and Target Branch / alpha toggles hidden
  - [ ] offroad settings (review training guide, terms, Wi-Fi join/forget, GitHub SSH keys, alert dismiss/back, reset, reboot persistence)
  - [ ] onroad UI, alerts, personality popups, and driver camera preview
  - [ ] UI diff against previous release (`openpilot/selfdrive/ui/tests/diff/`) and translations (non-English layout)
  - [ ] translations read by a fluent speaker
  - [ ] same guards and fixes on both devices
  - [ ] longest text, out of range values, number formatting, right-hand drive, Wi-Fi names with emoji
  - [ ] every toggle kept through onroad/offroad and reboot
  - [ ] every screen opened right after boot and hundreds of times (no crash, memory flat)
  - [ ] repeated quick actions (Wi-Fi connect/forget, toggles) end in the real state
  - [ ] state changes under open screens (network, update, alerts, going onroad with settings or keyboard open)
  - [ ] touch fuzzing (taps, swipes, flings, multi-finger, holds, edges, under dialogs)
  - [ ] error, cancel, and timeout of every flow (screen leaves its busy state)
  - [ ] screen recording frame by frame (frame rate, stale or flashing frames, animations)
  - [ ] sounds play fully, mic doesn't clip
  - [ ] user-visible changes signed off by their owner on a drive, and against the design
- [ ] build
  - [ ] `release-mici-staging` and `release-tizi-staging` match with models for both devices
  - [ ] release panda firmware (not `DEBUG`) flashes and matches signature
  - [ ] no submodules and no LFS files
  - [ ] `version.h`, `RELEASES.md`, and `initData.gitSrcCommit` match the release
  - [ ] log compatibility: new routes open in `LogReader` / comma connect, old routes still parse
  - [ ] every service logged at its rate, no secrets logged
- [ ] hardware
  - [ ] [AGNOS release checklist](https://github.com/commaai/agnos-builder/blob/master/TESTING.md) passes on staging
  - [ ] `RELEASE=1 test_onroad.py` and non-debug device tests pass on staging
  - [ ] all managed processes stay up onroad
  - [ ] fan, auto-brightness, display sleep/wake, and IR LED
  - [ ] ignition cycles (quick back-to-back), offroad sleep, low-voltage shutdown, thermal, memory (long drive), full disk (`deleter`), and idle power
  - [ ] Wi-Fi, hotspot, eSIM, SSH, metered uploads, and offline boot/drive (clock recovery)
  - [ ] hundreds of cold starts (onroad in time, one route per ignition)
  - [ ] every display panel through boots and brightness changes (colors)
  - [ ] USB devices and chestnut (unknown devices, missing or unplugged at boot, load, and mid-drive, GPS and radios unaffected)
  - [ ] every supported hardware and AGNOS version, oldest included (build from source, peripheral flashing)
- [ ] faults
  - [ ] crash or hang each process, peer, and car ECU (startup and mid-drive, alerts and fallback)
  - [ ] bad, late, NaN inputs and corrupt params (nothing latches)
  - [ ] power cut while engaged (no hard brake)
  - [ ] every alert (fires, right text, priority, and timing; torque and angle cars, both directions, several at once)
  - [ ] every disengagement and startup block shows its reason, also car-side cancels
  - [ ] every error in logs, `dmesg`, crash reports, and panda health explained
- [ ] endurance
  - [ ] 24 h onroad and offroad, uploads and updates running (memory, CPU, file handles, IPC, stray processes, loop time flat)
  - [ ] hundreds of transitions and rare events under heavy disk writes
- [ ] replay
  - [ ] model, DM, planner, and controls on scenario set and past bug reports (fixed limits and no worse than previous release)
  - [ ] scenario set covers rain, night, glare, faded lines, curves, intersections, stops, stopped and hard-braking leads, speed bumps
  - [ ] DM on poses, clothing, held objects, cabin accessories, car IR, night
  - [ ] model inputs, outputs, and run time on device match training and the PC
- [ ] drive
  - [ ] staging route (openpilot-long, stock-long, dashcam): cold boot to onroad, engage, override, calibration, DM, sound, valid GPS, cellular
  - [ ] comma connect: pairing, upload, dashcam clips, live camera (across segment rotation, slow network, every browser, while driving)
  - [ ] check crashlogs, MTBF, routes, and car coverage (unrecognized firmware, kernel panics)
  - [ ] per-car speed, steering, and actuators vs commanded, stock, and the human driver (launches, stops, set speed changes, curves)
  - [ ] fleet fault and disengagement rates per car and cause vs previous release
  - [ ] engage edge cases (every speed, right after disengage, behind stopped lead)
  - [ ] restart openpilot with the car on (no car fault)
  - [ ] learned params match ground truth (many routes, reverse, standstill, moving device between cars)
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
