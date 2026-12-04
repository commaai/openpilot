# Highway Maneuvers Testing Tool

> [!WARNING]
> openpilot does **not** brake for traffic in this mode. It follows the test profile at 65 mph regardless of what is ahead, so you are responsible for keeping a safe gap. Profiles also brake at up to 1 m/s² with no reason visible to drivers behind you. Use an empty stretch of highway with no close traffic ahead or behind, and press the brake or cancel the moment you need to.

Test your vehicle's longitudinal response at highway speed. Every maneuver starts and ends at 65 mph. Waves run whole cycles from their natural start, so sines and triangles start and end at 0 accel, and speed swings up from 65 mph and back. No maneuver commands more than ±1 m/s² or takes speed more than 2 m/s (4.5 mph) from 65 mph, which limits the longest period at each amplitude. The suite runs:

* **Sine waves:** ±0.1 and ±0.25 m/s² at 2 and 8 s periods, ±0.5 m/s² at 5 and 10 s, and ±1 m/s² at 2 and 6 s
* **Triangle waves:** ±0.5 m/s² at 4 s and ±1 m/s² at 8 s
* **Square waves:** ±0.25 m/s² at 10 s, ±0.5 m/s² at 8 s and ±1 m/s² at 4 s
* **Random noise:**
  * A baseline with no injected noise, to show the sensor noise floor.
  * 40 s of noise shaped like real `aTarget` noise: the rms of each band of periods matches the unfiltered plan on Toyota hybrids (0.062 m/s² rms in total, almost all of it in 4–20 s periods).
  * White noise peaking at 0.1 and 0.225 m/s² (0.039 and 0.089 rms). This is much faster noise than the real plan has.
  * For scale, `carState.aEgo` noise at highway speed is about 0.09 m/s² std and 0.3 m/s² at p99. The white noise runs treat half of that, 0.15 m/s², as a realistic peak and stay at or under 1.5x of it.
  * The noise uses fixed seeds, so every car sees the same sequence.

Each run lasts 16 to 20 seconds (40 for the real-spectrum noise). The whole suite takes about 6.5 minutes and 7 miles of highway (64–70 mph), not counting pauses.

## Instructions

1. Check out a development branch such as `master` on your comma device. openpilot longitudinal control must be enabled.
2. While offroad, enable "Highway Maneuver Mode" in Settings > Developer on the device. It sits next to "Longitudinal Maneuver Mode" and turns the other maneuver modes off. Alternatively, set the parameter manually with the vehicle off:

   ```sh
   echo -n 1 > /data/params/d/HighwayManeuverMode
   ```

   The highway daemon won't start if `LongitudinalManeuverMode` or `LateralManeuverMode` is also set.

3. Turn your vehicle back on and get onto the highway. You will see the "Longitudinal Maneuver Mode" alert.
4. Engage openpilot. Before each maneuver, openpilot brings the car to 65 mph (easing toward it if it isn't there already). Then it commands exactly 0 accel for 3 seconds, so every maneuver starts from a settled car. The alert shows the maneuver and how long it has left.
5. **Pausing and resuming:** press the brake or cancel, or press the gas, at any time. The current run is aborted. While disengaged, only the "Longitudinal Maneuver Mode" banner shows. Engage again whenever you're ready: openpilot sets up speed again and the same maneuver starts over from the beginning. Completed maneuvers are not repeated, so you can split the suite across exits, lanes or days of driving as long as openpilot stays on. A restart begins the suite again.
6. When the testing is complete, you'll see an alert that says "Maneuvers Finished". Turn off the vehicle and turn off Highway Maneuver Mode, or clear the parameter: `rm /data/params/d/HighwayManeuverMode`.
7. Visit https://connect.comma.ai and locate the route(s). Ensure "All logs" show as "uploaded".
8. Gather the route ID and then run the report generator. The file will be exported to `highway_reports` in this directory:

   ```sh
   python openpilot/tools/highway_maneuvers/generate_report.py 57048cfce01d9625/0000010e--5b26bc3be7 'new pcm compensation'
   ```

## Report

Only runs that completed count toward the summary. Aborted runs are listed, collapsed and marked, next to their repeat. Every run has a plot of the accel signals, speed, engagement and pedals.

On Toyotas the report also decodes the powertrain from the raw CAN in the logs, since the highway runs are mostly about how hard the car shifts or revs to follow the target:

* **Engine rpm** for every Toyota, plotted for each run, with its swing and fastest rise and fall in rpm/s.
* **Gear** on non-hybrids: the transmission's commanded gear and turbine rpm. Each run lists its downshifts, upshifts and the gears it used, and the plot shows the gear over time.
* **Engine on/off** on hybrids: the share of the run with the engine running and how many times it started. The rpm figures only count while the engine runs, leaving out the flare at each start and the spin-down at each stop.

The summary tables add these per maneuver.

* **Sine, triangle and square waves:**
  * Each signal is fitted at the wave's fundamental frequency over all but the first cycle, against `longitudinalPlan.aTarget`. The signals are `carOutput.actuatorsOutput.accel`, `carState.aEgo` and `deviceMotion`.
  * **Gain** is the response amplitude divided by the target amplitude. **Lag** is how far the response trails the target.
  * **Offset** and **speed drift** show a car that can't produce the full positive half at highway speed. That is a result, not an invalid run.
  * The RMS tracking error is shown both as-is and with the lag removed. The second shows shape errors on their own.
  * Square waves with half periods of at least 2 s also report the 10–90% rise time and overshoot of `aEgo` at each edge.
* **Noise:**
  * Each signal is compared to the injected noise at the best lag (within 1.5 s): **gain**, **correlation** and **lag**, plus its std.
  * Each signal's rms in bands of periods (4–20 s, 2–4 s, 1–2 s, 0.5–1 s, 0.25–0.5 s and under 0.25 s), so you can see which frequencies the car passes through, filters or adds.
  * The ride is summarized by the `aEgo` jerk RMS and the speed std.
  * Compare against the baseline run to separate the car's response from sensor noise.

# Stop and Go Maneuvers

Launches from a stop, for testing how quickly and cleanly the car leaves standstill. Enable "Stop and Go Maneuver Mode" in Settings > Developer while offroad, or `echo -n 1 > /data/params/d/StopGoManeuverMode`. Use an empty parking lot or road: each launch moves the car up to about 10 m, and openpilot brakes at 1.5 m/s² to stop between launches. Nothing brakes for obstacles.

Each launch holds the car stopped for 3 seconds, then steps `aTarget` straight to the launch accel and holds it for 3 seconds:

* **Stopped hold** (`shouldStop`, the way openpilot normally stops, so controls send the car's stopping accel, -2.0 m/s² on Toyota), then 0.12, 0.5, 1.0 and 2.0 m/s².
* **Max brake hold** (`aTarget` -3.5 with `shouldStop` off, Toyota's minimum accel), then 0.12, 0.5, 1.0 and 2.0 m/s². openpilot only commands max brake once the car is stopped. In normal driving a stop holds at max brake when openpilot was braking that hard as the car came to rest, since the stopping state keeps any accel below -2.

0.12 m/s² is one Toyota accel frame at its 4 m/s³ rate limit, the smallest launch that clears the hold in one step.

The list runs twice, about 3 minutes of driving with stops. As with the highway maneuvers, pressing the gas or brake or disengaging during a hold or launch aborts it, and it repeats once the car is stopped and engaged again.

The same `generate_report.py` handles these routes. For each launch it reports every link from the `aTarget` step to the car moving: when the accel controls send turns positive, when the accel sent to the car turns positive, and when the car starts moving, plus the hold accel, speed after 3 s and the launch's peak accel and jerk. A launch that doesn't move within 3 s is counted as "did not move", not dropped. A max brake launch is invalid when the PCM was in standstill, since controls then stay in the stopping state and only send -2, or when the car wasn't sent max braking.
