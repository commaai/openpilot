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
  - [ ] flash with `flash.comma.ai` (`qdl.js`) and `ultimate_provisioning`
  - [ ] drive on fresh install
  - [ ] uninstall / factory reset -> Wi-Fi in setup -> reinstall
- [ ] UI
  - [ ] update states, text, release notes, onboarding, and Target Branch / alpha toggles hidden
  - [ ] offroad settings (review training guide, terms, Wi-Fi join/forget/switch in quick succession, GitHub SSH keys, alert dismiss/back, reset, persistence across reboot and onroad)
  - [ ] onroad UI, alerts, personality popups, and driver camera preview
  - [ ] UI diff against previous release (`openpilot/selfdrive/ui/tests/diff/`) and translations (non-English layout, new strings checked by a speaker)
  - [ ] error, cancel, and back paths of every flow: wrong input, no network, power cut during install or update
  - [ ] fuzz: random taps and swipes during every transition, and out-of-range values in every message the UI reads: no crash, glitch, or stuck state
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
  - [ ] fault injection at startup and mid-drive: crash or hang each process, make each model output NaN, run out of memory, lose each sensor, CAN bus, the panda, external GPU, modem, GPS, and network: alerts, falls back, recovers, nothing left running
  - [ ] 24 h soak and hundreds of each transition (engage, ignition, screen wake, open and close each screen): memory, CPU, file handles, loop lag, and link errors stay flat
  - [ ] every new error in logs, `dmesg`, crash reports, and panda health is explained
- [ ] against the previous release, and against fixed limits
  - [ ] replay model, DM, planner, and controls on a fixed scenario set (stops, red lights, exits, curves, intersections, lane changes, cut-ins, stopped leads, unmarked roads, night, rain, glare, DM poses and objects) plus every segment from past bug reports, and run `longitudinal_maneuvers`
  - [ ] drives on the release candidate, per car and device: disengagements, overrides, faults, each alert per hour, time under set speed, tracking error, jerk, and learned parameters
- [ ] drive
  - [ ] staging route (openpilot-long, stock-long, dashcam): cold boot to onroad, engage, override, calibration, DM, sound, valid GPS, cellular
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
