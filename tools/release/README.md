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
  - [ ] Target Branch change with update staged (no stale install, correct UI state)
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
  - [ ] translations reviewed (wording, every language)
  - [ ] UI fixes on both mici and tizi
  - [ ] edge cases (long text, out-of-range values, number formatting, right hand drive, emoji in Wi-Fi names)
  - [ ] toggle persistence (onroad/offroad, reboot)
  - [ ] open every screen (right after boot, hundreds of times, no crash or memory growth)
  - [ ] rapid repeated taps (Wi-Fi join/forget, toggles, correct final state)
  - [ ] state changes with screens open (network, update, alerts, going onroad from settings or keyboard)
  - [ ] random touch input (taps, swipes, multitouch, long press, screen edges, behind dialogs)
  - [ ] every error, cancel, and timeout path (no stuck spinner)
  - [ ] screen recording frame by frame (FPS, stale or flickering frames, animations)
  - [ ] sounds (play fully) and microphone (no clipping)
  - [ ] UI changes match design (tested on a drive)
- [ ] build
  - [ ] `release-mici-staging` and `release-tizi-staging` match with models for both devices
  - [ ] release panda firmware (not `DEBUG`) flashes and matches signature
  - [ ] no submodules and no LFS files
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
  - [ ] 24h onroad and offroad with uploads and updates (memory, CPU, open files, process count, and loop times don't grow; all processes, not only openpilot's)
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
- [ ] push staging to `release-mici` and `release-tizi`
- [ ] tag the release on the release master branch commit (`git_src_commit`): `git tag v0.X.X <commit-hash> && git push origin v0.X.X`
- [ ] create GitHub release
- [ ] final test install on `openpilot.comma.ai`
- [ ] update factory provisioning
- [ ] close out milestone and issue
- [ ] post on Discord, X, etc.
```
