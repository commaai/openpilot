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
Test the staging build on comma 3X and comma four, release and dev builds, against the previous release. Run the real code and fake only what is missing (car, server, peer), and make the fakes fail. After the colon is what passing looks like. A bug already in the previous release is not a blocker, but file it.

- [ ] updates and install
  - [ ] previous releases, `master`, and `nightly-dev` -> new release and back, and fresh install, flash, and factory reset by every path: AGNOS, panda, and the right branch install, user data and pairing kept, dev params cleared
  - [ ] stage an update and change its branch, go offline, or cut power during download and install: nothing stale installs, the UI shows the true state, the next try recovers
- [ ] UI
  - [ ] every screen, alert, setting, and value in every state, language, region, and right-hand drive, with longest and outside text: matches the code and its design, same guards on both devices, diff against previous release
  - [ ] change any value or state (network, update, alerts, car on) under any open screen, dialog, or keyboard: everything shown updates, onroad view and alerts take over
  - [ ] fuzz taps, swipes, flings, multi-finger touches, and holds along every navigation path: only the element under the finger acts, once, scrolling tracks the finger, no crash
  - [ ] every string read by a fluent speaker of each language: same meaning as the English
  - [ ] error, cancel, timeout, reboot, and ignition during every flow and long action: the screen leaves its busy state and says why
  - [ ] every text field past its limit and with invalid input: rejected with a message or accepted by the backend
  - [ ] record every transition and camera view frame by frame, onroad over a full drive: target frame rate, no stale, torn, or wrong frame, ends where it should; every sound plays fully every time, the mic doesn't clip
- [ ] build
  - [ ] both staging branches: right models, release panda firmware, no submodules or LFS files, version and commit match
  - [ ] every service and field logged at its rate, every sensor against a reference reading, no secrets, new and old routes open in every log tool
- [ ] hardware
  - [ ] [AGNOS release checklist](https://github.com/commaai/agnos-builder/blob/master/TESTING.md), `RELEASE=1 test_onroad.py`, and device tests pass
  - [ ] watch the real screen of every panel through hundreds of boots, wakes, and brightness changes: right colors and image
  - [ ] every temperature band, IR LED, sleep, low and noisy voltage, parked drain over days: power as before
  - [ ] hundreds of cold starts and ignition cycles, also with low memory: onroad within a fixed time, one route per ignition, no fault
  - [ ] full disk and every cache at its limit: current drive kept, oldest goes first, uploads match the file and go once
  - [ ] Wi-Fi, cellular, roaming, eSIM on several carriers, hotspot, SSH, and offline drives: status matches real connectivity, no kernel panic
  - [ ] every supported hardware revision, panel, and USB device, also unknown ones: sensors, GPS, and radios read as without it, no transport errors, a reset or replug mid-drive recovers without a reboot, firmware updated
- [ ] faults
  - [ ] crash, hang, or cut power to every process, peer, sensor, and the device, at startup and mid-drive: alerts, falls back, recovers, no hard brake
  - [ ] bad, missing, late, repeated, and NaN inputs, saved files, and clocks: every process starts, nothing latches, each edge acts once
  - [ ] every state with several writers, under stress: no lost or stale write
  - [ ] every engagement, DM, and startup-block state through every path: right alert and reason, shown until it clears
  - [ ] every error in logs, `dmesg`, crash reports, and panda health explained
- [ ] endurance
  - [ ] 24 h and hundreds of every transition and rare event, onroad and offroad, under heavy disk writes: memory, CPU per core of every process and the OS, handles, loop time, and disk writes flat, no fault
- [ ] replay
  - [ ] model, DM, localization, planner, and controls on every road situation, hard-braking leads, and past bug report: each metric within a fixed limit and no worse than previous release
  - [ ] every alert, detector, and threshold with real noise: right timing, no false positives or flicker
  - [ ] DM on every pose, clothing, held object, and cabin, day and night: no false alerts
  - [ ] model inputs, outputs, and run time on device match training and the PC
  - [ ] replay, cabana, jotpluggler, and clip on a real route with every flag: match LogReader and the video
- [ ] drive
  - [ ] staging route (openpilot long, stock long, dashcam): cold boot to onroad, engage, override, calibration, DM, sound, GPS, cellular
  - [ ] every supported car: disengagements, faults, and alerts by cause, every car fault root-caused, speed, steering, and actuators vs commanded and the human driver on the same roads
  - [ ] every actuator message field, gear, and rpm vs a stock drive: no state stock never sends
  - [ ] learned parameters in every state, reverse and standstill included: match ground truth
  - [ ] engage at every speed, right after a disengage, and behind a stopped lead, every button, pedal, and setting extreme: same as stock and the UI, no car fault
  - [ ] restart openpilot every way with the car on: no car fault, every peripheral works as after a clean boot
  - [ ] move the device between cars, an unrecognized car, short drives: learned values neither carry over nor get lost
  - [ ] connect pairing, uploads, and every remote call and stream from every client, hundreds of times, on slow networks, while driving with uploads queued, with bad arguments: right result or a clear error within a fixed time, drive unaffected
  - [ ] every alpha feature on every car it supports: no crash, every message allowed by safety
  - [ ] crashlogs, MTBF, kernel panics, car coverage, unrecognized firmware in every region, and every new event or param in every list that names it
  - [ ] every user-visible change signed off by its owner on a drive
  - [ ] new features, risky changes, and every past fix in rewritten code still hold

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
