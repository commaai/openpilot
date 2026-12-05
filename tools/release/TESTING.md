# Running the release checks

How to run the Testing checks in [README.md](README.md), by hand or with agents. Each check names what to do and, after the colon, what passing looks like. A check passes only when that is shown, not when nothing went wrong.

## Setup
- Test the exact staging build on both devices, and compare against the previous release.
- Split the checks by area and give each tester one area, the list of known issues, and the previous release to compare with.

## How to test
- Run the real code. Replace only what is missing (a car, a camera, a server) with a fake, and keep everything else real: processes, params, messaging, the UI rendered offscreen, the C++ daemons built from the checkout.
- Make the fakes misbehave. A peer that connects and then goes silent, restarts, rejects, or answers slowly. A device that drops off, comes back slower, in its bootloader, or as a different device. Input that is late, repeated, out of range, empty, or not finite.
- Interrupt every step: signal, ignition off, reboot, and power cut, at each point of a flow, then check what the next boot and the next drive see.
- Compare the two devices: a guard or fix in one UI or code path should exist in the other.
- Diff against the previous release: list what changed code used to guarantee and check each guarantee still holds.
- Run what can only be seen on hardware on a real device: onroad with a replayed car, resets and replugs, heat, long soaks.
- Use real drive logs as ground truth: rates, values that never change, events that fire on every drive, recurring errors across many devices.
- Run long and repeated: hundreds of transitions, a day of uptime, and soaks in compressed time for counters and saved values.

## Reporting
- One report per problem: what the user sees, the exact steps or command and the lines that show it, the code location, and the check that found it.
- Reproduce before reporting. Say how it is known: reproduced, seen in logs, or read in code only.
- Search open and closed issues and pull requests first, and read the comments of closed ones: the problem may be tracked elsewhere.
- Check the trigger can happen on a stock device. Note anything that needs a rare condition.
- A problem that is in the previous release is not a release blocker, but report it.
