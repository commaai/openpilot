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
  - [ ] fresh install with `openpilot-test.comma.ai` and `installer.comma.ai` (current and previous AGNOS, updater UI and keyboard)
  - [ ] flash with `flash.comma.ai` (`qdl.js`) and `ultimate_provisioning`
  - [ ] drive on fresh install
  - [ ] uninstall / factory reset -> Wi-Fi in setup -> reinstall
- [ ] UI
  - [ ] update states, text, release notes, onboarding, and Target Branch / alpha toggles hidden
  - [ ] offroad settings (review training guide, terms, Wi-Fi join/forget, GitHub SSH keys, alert dismiss/back, reset, reboot persistence)
  - [ ] onroad UI, alerts, personality popups, and driver camera preview
  - [ ] first minute onroad after a cold boot on an openpilot longitudinal car (path color, lead marker)
  - [ ] UI diff against previous release (`openpilot/selfdrive/ui/tests/diff/`) and translations (non-English layout)
- [ ] build
  - [ ] `release-mici-staging` and `release-tizi-staging` match with models for both devices
  - [ ] release panda firmware (not `DEBUG`) flashes and matches signature
  - [ ] no submodules and no LFS files
  - [ ] `version.h`, `RELEASES.md`, and `initData.gitSrcCommit` match the release
  - [ ] log compatibility: new routes open in `LogReader` / comma connect, old routes still parse
- [ ] hardware
  - [ ] [AGNOS release checklist](https://github.com/commaai/agnos-builder/blob/master/TESTING.md) passes on staging
  - [ ] `RELEASE=1 test_onroad.py` and non-debug device tests pass on staging
  - [ ] all managed processes stay up onroad
  - [ ] fan, auto-brightness, display sleep/wake, and IR LED
  - [ ] ignition cycles (quick back-to-back), offroad sleep, low-voltage shutdown, thermal, memory (long drive), full disk (`deleter`), and idle power
  - [ ] Wi-Fi, hotspot, eSIM, SSH, metered uploads, and offline boot/drive (clock recovery)
  - [ ] out of memory onroad (a leaking process, `updated` running `git gc`): device recovers, no leftover processes
  - [ ] GPS fix and `qcomgpsd` after many cold boots, a modem restart mid-drive, and 10+ min onroad without data
  - [ ] faults at startup and mid-drive: missing radar alerts, chestnut USB error or bad output falls back and recovers
- [ ] driving, against the previous release
  - [ ] replay both releases' model and planner on a fixed set of hard segments (stop signs, red lights, exits, curves, lane changes in curves, stopped queues): stops before the line, curve margin, lane changes complete
  - [ ] longitudinal maneuvers in sim: set speed drop with no lead, unresponsive driver, hard-braking lead; diff of planner constants
  - [ ] new driver monitoring model: false positive set (text on clothing, cups, head on hand)
  - [ ] fleet nightly vs previous release, per car: driver brakes at stops, engaged FCW, time under set speed, lane change aborts, DM alerts per hour, cruise faults near engage, gas and brake at once
- [ ] drive
  - [ ] staging route (openpilot-long, stock-long, dashcam): cold boot to onroad, engage, override, calibration, DM, sound, valid GPS, cellular
  - [ ] staging route scenarios, day and night: stop signs and red lights without pedals, highway exit, lane changes (one in a curve), stop and go in each personality, unmarked roads
  - [ ] comma connect: pairing, upload, dashcam clips, live camera (across segment rotation)
  - [ ] check crashlogs, MTBF, routes, and car coverage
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
