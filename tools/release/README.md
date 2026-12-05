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
Test on both comma 3X and comma four. How to run these checks: [TESTING.md](TESTING.md).

- [ ] updates
  - [ ] previous and 2+ releases back, `master`, and `nightly-dev` -> new release and back: AGNOS updates, panda reflashed, dev params cleared, `initData.dirty == False`
  - [ ] update keeps params, Wi-Fi, SSH keys, calibration, and pairing
  - [ ] stage an update, then change, retract, or rewind its branch, or go offline before the reboot: nothing stale installs and the UI shows the true state
  - [ ] no network, stalled, failing, and truncated downloads, and power cut during install and update: progress moves, an error is shown, the next try recovers
- [ ] install
  - [ ] fresh install with `openpilot-test.comma.ai` and `installer.comma.ai`, and build from source, on current and previous AGNOS, with branch names that need quoting: the right branch installs and drives
  - [ ] flash with `flash.comma.ai` and `ultimate_provisioning` from several hosts and cables
  - [ ] uninstall / factory reset -> Wi-Fi in setup -> reinstall
- [ ] UI
  - [ ] every check below on release and dev builds: every guard, limit, and fix on one device also on the other
  - [ ] update states, text, release notes, onboarding, and Target Branch / alpha toggles hidden
  - [ ] every setting kept across reboot and onroad, and enforced in every state of the code that uses it
  - [ ] onroad UI, alerts, personality popups, and driver camera preview
  - [ ] UI diff against previous release (`openpilot/selfdrive/ui/tests/diff/`) and against its design
  - [ ] every translated string in every language: meaning, fit, glyphs, and a language switch redraws every screen without a reboot
  - [ ] outside text (Wi-Fi names, usernames, branch names) in every script, with emoji and odd bytes: shows right and reaches the network unchanged
  - [ ] every alert, value, and limit in every state, longest text, out of range, no data, and right-hand drive: matches what the code does on that device
  - [ ] every transition frame by frame, target frame rate on every screen and onroad over a full drive
  - [ ] fuzz taps, swipes, multi-finger touches, holds, drags that start outside a target, and items scrolled under a header: only the element under the finger acts, once, lists of every length scroll right
  - [ ] every screen after boot, offline, and reopened from every path: no crash, flicker, or stale content
  - [ ] Wi-Fi join, forget, and switch quickly, status matches real connectivity
  - [ ] error, cancel, back, backend failure, and timeout of every flow: the screen leaves its busy state and says why
  - [ ] every text field at its length limit, past it, multibyte, and invalid: rejected with a message or accepted by the backend
  - [ ] change every shown value and background state (network, update, alerts) under an open screen or keyboard: every place showing it updates and typed text stays
  - [ ] interrupt every long action with screen timeout, ignition, and reboot: the result is shown and kept
  - [ ] open every setting and confirm page, engage, then confirm: blocked or applied safely
  - [ ] bump each terms and training version on an existing install with the car on: onroad stays blocked until done
  - [ ] start the car and raise each alert type with every screen, dialog, and preview open, stopped and moving: the onroad view and the alert show
  - [ ] every sound plays fully every time, in a quiet and loud cabin, mic doesn't clip
- [ ] build
  - [ ] `release-mici-staging` and `release-tizi-staging` match with models for both devices
  - [ ] release panda firmware (not `DEBUG`) flashes and matches signature
  - [ ] no submodules and no LFS files on any prebuilt branch
  - [ ] `version.h`, `RELEASES.md`, and `initData.gitSrcCommit` match the release
  - [ ] every service, file, and field logged per device at its expected rate and size, live, with no gaps, and no secret param logged
  - [ ] new routes open in every log tool, old routes still parse
- [ ] hardware
  - [ ] [AGNOS release checklist](https://github.com/commaai/agnos-builder/blob/master/TESTING.md) passes on staging
  - [ ] `RELEASE=1 test_onroad.py` and non-debug device tests pass on staging
  - [ ] all managed processes stay up onroad and exit cleanly
  - [ ] every temperature band and the fan, auto-brightness, display sleep/wake, IR LED, and display test screens
  - [ ] ignition cycles back-to-back and after every off time, onroad within a fixed time
  - [ ] offroad sleep, low-voltage shutdown, idle power, and a sagging and noisy 12 V supply
  - [ ] parked wakeups, battery drain, and next start per car brand from fleet data
  - [ ] full disk and every cache at its limit, with every folder the device creates and route counts across their whole range: the current drive is kept, the oldest goes first
  - [ ] every upload path: bytes match the file, size caps apply, uploaded once, recording options respected for older files
  - [ ] Wi-Fi weak and roaming while engaged, cellular roaming, hotspot, eSIM on several carriers, SSH, metered uploads, and offline boot and drive with the clock recovering
  - [ ] every hardware variant, sensor, accessory, and USB device, also unknown ones and ones sharing an accessory's USB IDs: signals unchanged, old firmware updated, a failed or skipped flash reported and retried
- [ ] faults
  - [ ] crash and hang every process at startup and mid-drive, including installer and updater
  - [ ] every saved setting and file empty, out of range, and the wrong type: every process and screen still starts
  - [ ] NaN from every model, transient errors, and loss and return of every sensor, bus, panda, GPU, modem, and network: alerts, falls back, recovers, on first load
  - [ ] one bad value in each process's inputs, then good data: every filter and held state recovers or alerts
  - [ ] boot with no valid clock, a clock past every hardcoded date, and no network: every block and alert from saved state is up before going onroad, local actions still work, and every step waiting for them runs when they arrive
  - [ ] stop each process's producers mid-run: every consumer stops using the last value
  - [ ] drop, delay, and repeat every input frame: each button and edge acts exactly once
  - [ ] every network call, subprocess, handshake, and startup wait with a peer that goes silent, restarts, rejects, or never starts, and with a signal or ignition off: it times out, shows a failure, and saves nothing wrong for the next drive
  - [ ] every state written by more than one thread, process, or screen, under stress: no lost or stale write, locked settings stay locked
  - [ ] reset or replug each peripheral and USB accessory offroad and mid-drive, also coming back slower or in its bootloader: its daemon, state, icon, and alerts recover without a reboot
  - [ ] every engagement and driver monitoring state, pre-enabled and lockouts included, through every path and reset: leaves on every disable event with its alert, lockouts last as stated
  - [ ] every startup block, offroad alert, and feature lost mid-drive shows its reason after ignition off, also if the cause recovered, stays up through retries, and clears without a reboot
  - [ ] device crash or power cut while engaged: no hard brake, no latched car fault
  - [ ] hundreds of cold starts with no fault or alert
  - [ ] every error in logs, `dmesg`, crash reports, and panda health explained
- [ ] endurance
  - [ ] 24 h onroad and offroad with uploads, updates, and remote features running
  - [ ] hundreds of every transition and rare event under heavy disk writes: engage, restart, ignition, screen wake, camera switches, screens
  - [ ] memory, CPU of every process and the OS, file handles, IPC, loop time, link errors, and disk writes stay flat, driving and parked
- [ ] replay
  - [ ] each metric within a fixed limit and no worse than previous release
  - [ ] model, DM, localization, learners, planner, and controls on every road situation, past bug reports, and a random sample
  - [ ] DM on every pose, clothing, held object, and car cabin at night
  - [ ] lane position, curve speed, stops, leads, lane changes, and launches vs the human driver
  - [ ] model inputs match training, on-device outputs, run time, and memory match after every dependency bump
  - [ ] every alert, detector, and derived flag: right timing and text, matches ground truth, no false positives
  - [ ] every threshold behind a shown state or sound, with log-sized noise on it: no flicker
  - [ ] replay, cabana, jotpluggler, and clip on a real route from any directory with every flag: route slices and decoded signals match LogReader, overlays line up with video, files round-trip
- [ ] drive
  - [ ] staging route (openpilot-long, stock-long, dashcam): cold boot to onroad, engage, override, calibration, DM, sound, valid GPS, cellular
  - [ ] every supported car and device, each metric within a fixed limit and no worse than previous release
  - [ ] disengagements, faults, and alerts by cause, car-side ones root-caused
  - [ ] speed vs set and road speed, tracking error, oscillation, jerk, and accel, actuators, gear, and rpm vs commanded and stock
  - [ ] steering at stops matches the human driver
  - [ ] learned parameters match ground truth in every driving state
  - [ ] move the device between cars with ignition flickers, an unrecognized-car drive, and short drives: no learned value carries over or is lost, progress saved before the drive ends
  - [ ] every gear, button, and pedal position per brand: same result as stock
  - [ ] every setting at its minimum and maximum: car does what the UI shows
  - [ ] engage at every speed and angle, right after a disengage, and behind a stopped lead: delivers what is commanded from the first frame, no car fault
  - [ ] restart every way with the car on, cause every car-side cancel: every disengagement shows why
  - [ ] comma connect pairing from every phone and browser, every upload option in any order, every remote feature and call with edge and invalid arguments from cold, offroad and while driving: right result or a clear error
  - [ ] every alpha feature (alpha long, navigation, SecOC) on every car and route type it supports: no crash, every message allowed by safety, guidance right
  - [ ] check crashlogs, MTBF, routes, and car coverage, fault and alert rates per unit
  - [ ] every new event, param, and setting added to every list that names them
  - [ ] every changed car's routes pass the new safety, every unrecognized firmware added
  - [ ] test new features and risky changes since previous release
  - [ ] every past fix in rewritten or ported code still holds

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
