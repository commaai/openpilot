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
  - [ ] interrupted download / flaky network recovery
- [ ] install
  - [ ] fresh install with `openpilot-test.comma.ai` and `installer.comma.ai` (current and previous AGNOS, updater UI and keyboard), and a build from source
  - [ ] flash with `flash.comma.ai` (`qdl.js`) and `ultimate_provisioning` (several hosts, ports, and cables, weak ones too: boots or clearly fails)
  - [ ] drive on fresh install
  - [ ] uninstall / factory reset -> Wi-Fi in setup -> reinstall
- [ ] UI
  - [ ] update states, text, release notes, onboarding, and Target Branch / alpha toggles hidden
  - [ ] offroad settings (review training guide, terms, Wi-Fi join/forget/switch in quick succession, GitHub SSH keys, alert dismiss/back, reset, persistence across reboot and onroad)
  - [ ] onroad UI, alerts, personality popups, and driver camera preview
  - [ ] UI diff against previous release (`openpilot/selfdrive/ui/tests/diff/`) and translations (non-English layout, every string checked by a speaker)
  - [ ] UI against its design, not only the previous release: every alert in every engagement state and car type, every value over its full range (out of range and NaN too), the longest text in every field, right-hand drive, every new or changed onroad visual driven by people new to it (engagement state and every value read right at a glance), video of every transition frame by frame, target frame rate with every camera frame shown once
  - [ ] fuzz, on release and dev builds: random taps and swipes on every element and during every transition, background events (network, alerts, onroad) during input, lists of every length (scroll bars and fades only when needed, moving the right way), every screen right after boot, after idling, and reopened by every route: every tap lands on the element under it, no crash, flicker, stale content, or stuck state
  - [ ] error, cancel, and back paths of every flow: wrong input, no network, power cut during install or update
  - [ ] every sound plays every time, fully, at every volume in a quiet and a loud cabin, and the mic doesn't clip
- [ ] build
  - [ ] `release-mici-staging` and `release-tizi-staging` match with models for both devices
  - [ ] release panda firmware (not `DEBUG`) flashes and matches signature
  - [ ] no submodules and no LFS files, on every branch users can install
  - [ ] `version.h`, `RELEASES.md`, and `initData.gitSrcCommit` match the release
  - [ ] log compatibility: every service at its expected rate and every file (thumbnails too) of every segment is written with no gaps and opens in every log tool (`LogReader`, comma connect, useradmin, cabana, PlotJuggler, replay), old routes still parse
- [ ] hardware
  - [ ] [AGNOS release checklist](https://github.com/commaai/agnos-builder/blob/master/TESTING.md) passes on staging
  - [ ] `RELEASE=1 test_onroad.py` and non-debug device tests pass on staging
  - [ ] all managed processes stay up onroad
  - [ ] fan (duty against temperature over a drive), auto-brightness, display sleep/wake, and IR LED
  - [ ] ignition cycles (quick back-to-back, and after every off time from seconds to overnight: onroad with sound and every process within a fixed time), offroad sleep, low-voltage shutdown, thermal, memory (long drive), full disk (`deleter` keeps the current drive), and idle power
  - [ ] Wi-Fi (weak and roaming too, joined and lost over and over while engaged with no panic or freeze, every network status shown matches real connectivity for 30 min), hotspot, eSIM (other providers too), SSH, metered uploads, and offline boot/drive (clock recovery, bad times from GPS, modem, and network rejected)
  - [ ] every hardware variant (display panel with black, grey, and colour test screens, modem, storage, IMU, every logged sensor and temperature checked against a reference reading), every accessory and unrelated USB device plugged in, peripherals flashed from old firmware, GPS, cell, and Wi-Fi signal unchanged with each accessory, a sagging and noisy 12 V supply, and several nights parked in each car brand on many units (no spurious wakes, reaches sleep, then starts: boots, no car or panda faults)
  - [ ] fault injection at startup and mid-drive: crash or hang each process (installer and updater too), make each model output NaN, one transient error and a full loss of each sensor, CAN bus, the panda, external GPU, modem, GPS, and network, then plugged back (status, alerts, and the feature it enables follow, from logs too), a whole-device crash or power cut in stop-and-go and at speed on every car (hands back with no hard brake or latched car fault), low memory and a cold cache at boot: alerts, falls back, recovers, nothing left running
  - [ ] 24 h soak onroad and offroad with background work running (uploads, updates, remote features) and hundreds of each transition (engage, restart paths, ignition, screen wake, speed thresholds and camera switches, open and close each screen, remote connections, each one working from cold) and every rare event under heavy disk writes: memory, CPU of every process including the OS, file handles and IPC slots, worst-case loop time, remote action latency (within a fixed budget, idle and while uploading), and link errors stay flat, nothing unexpected is raised, and no displayed or recorded frame is tinted or corrupt
  - [ ] every error in logs, `dmesg`, crash reports, and panda health is explained, not only new ones
- [ ] driving, each metric within a fixed limit at every event, not only on average, and no worse than the previous release
  - [ ] replay model, DM, localization and learners (against ground truth, never stuck in an error that blocks engaging), planner, and controls on a fixed set covering every road situation (stops, red lights, exits, curves, intersections, lane changes, cut-ins, stopped, braking, turning off, and slowly departing leads, traffic, unmarked roads, bumps, night, rain, glare) and every attentive driver (poses, clothing, held and mounted objects like phones and screens, cabins and their lights at night), plus every segment from past bug reports and a large random sample of segments, closed loop where possible, and run `longitudinal_maneuvers`: lane position, path, speed in curves and traffic, stop and go decisions, lead detection distance, minimum gap and time to collision behind hard-braking leads, lane change completion, and launch and stop profiles per personality against the human driver; model inputs match training, and on device, outputs, run time, and memory match the previous release after every dependency bump
  - [ ] drives on the release candidate, for every supported car and device (per unit too: fault rates, sensor, power, and comms health, outlier units against the same car flagged and replaced): disengagements by cause (each shows its own alert), overrides, faults (car-side ones root-caused with a read of the car's DTCs, rates across all users), each alert per hour (power, thermal, and comms ones too), time under set speed and under the road's speed with no lead (hills too), tracking error by direction and speed down to standstill (no wheel motion the human driver didn't make), oscillation, time held at a clamp or rate limit, jerk, accel delivered vs commanded, actuator commands, gear, and rpm vs stock, and learned parameters (frozen in reverse and at standstill, relearned when a device moves to another car and back)
  - [ ] every setting at its extremes (big set speed steps up and down, a set speed far above the road's (speed still follows the road and traffic), personalities): the car does what the UI shows, within a fixed time
  - [ ] engage and re-engage at every speed and steering angle, and restart openpilot every way with the car on: smooth actuator response that delivers what is commanded in the first seconds (worst case, not average, close behind a stopped lead too), no car fault, and every disengagement, car-initiated too (cause each car-side cancel: low traction, stability control, brake hold), shows why
  - [ ] trigger every alert and event in replay, alone and together: each fires and clears with the right timing, priority, and text, derived flags match the logged ground truth, and no realtime loop lags; every detector replayed over many routes has no false positives
- [ ] drive
  - [ ] staging route (openpilot-long, stock-long, dashcam): cold boot to onroad, engage, override, calibration, DM, sound, valid GPS, cellular
  - [ ] comma connect in every browser: pairing, upload (each option, in any order), dashcam clips, live camera (across segment rotation), and every remote API call and live stream feature
  - [ ] check crashlogs, MTBF, routes, and car coverage: device reboots and kernel panics per drive-hour, fault rates per unit across all users (outlier units flagged for replacement), every changed car's routes pass the new safety, every unrecognized firmware is added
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
