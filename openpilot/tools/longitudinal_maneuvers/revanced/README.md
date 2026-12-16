# Model Y fits

`plan-long-revanced` uses the Springbock network from openpilot master on Chestnut. The two big fits
require vision checkpoint `f22e06e5/56320` and on-policy actor `96459b27/32768`. Both use the same
architecture and targets as the small fits. Each pair has its own weights and camera history.

The big network and both camera warps must be present as complete files. Without Chestnut or with
LFS pointers, modeld uses the small model. A runtime switch to small clears the fit input and filter state.
An unrecognized big checkpoint uses the existing plan-long and model steering paths without either fit.

The big fits use paired camera replays from two drives. Training uses manual samples at least five seconds
from engagement changes and wheel-derived acceleration. The offline xx turn and keep labels help align
maneuvers during replay. They are unavailable at runtime. The separate evidence from route 3a uses
recorded interventions and simulated longitudinal responses along a fixed lateral path.

## Steering

The steering regression includes the active desire and the number of model frames since its rising edge.
It uses the input sent to the driving model before the lane-change helper updates. The camera model receives one pulse.
The fit continues to see the command while the helper keeps it active. Losing the matching blinker, a blind-spot warning,
opposing steering input or an interrupted fit clears the command. A held blinker cannot restart it.

Five features per desire family capture direction, elapsed time, disagreement between the plan and the action,
recent yaw changes and the longer plan shape. Left and right share mirrored weights. The predicted desire state
scales these features, which enter the same bounded regression as the base features. The weights were estimated on
the two manual drives with the original coefficients frozen. With no accepted command the base result is unchanged.

### Turn and keep timing

On the Model Y, a directional blinker can prompt one turn or keep. The existing lane-change helper has priority.
Two logistic heads read two seconds of speed and visual desire forecasts. Four successive scores must agree with
the direction and maneuver of the strongest near-term nonempty visual prediction, which must exceed 0.35.
The original turn classifier waits for braking to ease below 20 mph. Keeps can occur at higher speeds.
The helper checks for steering input, blind spots, four seconds of recent lane-change forecasts, valid controls
and continuous model frames. It suppresses an existing signal on a loss of activation or a gap.

On the supported big model, a second classifier can add a turn on approach when the original classifier
is silent. It was fit to timing sweeps against wheel-speed and yaw paths. It requires a signal held
for at least 0.8 s, speed below 8 m/s, consistent same-side forecasts, and no recent lane or keep evidence
on that side. It cannot request a keep or a lane change. Timing can still be late or miss a turn entirely.

The pulse goes to the driving model and fit on one frame. Its effect on the camera model can persist for 6.6 s
after the indicator goes off. It can affect both steering and speed. This is experimental timing without route
guidance. The classifier misses most maneuvers and can be several seconds early or late. The replay checks measure
trigger timing on recorded observations. They do not establish that a maneuver is clear or that the car completes it.

The steering fit is enabled for the Tesla Model Y fingerprint.
The existing lane-center correction, lane-change state machine, control limits and longitudinal policy remain in place.
Missing actions, invalid frames and warm-up retain the parent steering path. At or below 0.3 m/s modeld
holds the previous curvature. The predictor uses the same 23 validated frames as LongFit and reads only the last 11.
It never feeds the fitted action into either model's input history.

The target is steering-derived curvature 200 ms after model publication. On the engaged part of the reference drive,
the lag to measured steering was about 220 ms for levels and 140 ms for changes. Engaged samples were excluded from
fitting and scoring. Stopped actions can contain the driver's current steering, so we exclude them and use only planned
motion for the history differences. The predictor uses the original action, speed, the full published plan including
position spreads, lane and edge estimates, leads, desire probabilities and disengagement outputs. The logs do not
contain the raw network's velocity or rotation spreads. The mapping is antisymmetric under left/right reflection.

The starting estimate uses plan yaw rate at 352 ms and planned speed. A robust ridge regression corrects this estimate,
with an additional loss on consecutive changes. The final correction from the original action is bounded by
0.9 divided by max(speed, 4) squared in inverse meters, before the lane correction. There is no additional output filter.

## Reproduce the original single-drive lateral fit

Run from the repository root with `PYTHONPATH=.`. Use a private working directory with the route-aligned steering
targets, intent index and paired replay histories. The extraction and audit scripts are archived with these inputs on
the NVMe drive. The archive contains the original small-model logs, camera timestamps and matched xx replays.

```bash
code=openpilot/tools/longitudinal_maneuvers/revanced
python "$code/train_lateral.py" "$ARCHIVE" "$WORK"
python -m pytest -q "$code"
```

The trainer reads `ARCHIVE/logs/`, `ARCHIVE/full/predictions.npz`, `ARCHIVE/*.replay.npz`, `WORK/targets.npz`,
`WORK/intent.npz` and `WORK/extra/*.replay.npz`. It computes each replay's history separately. It writes
`WORK/results.npz` with five held-out blocks separated from training by a minute on either side. It also writes
`WORK/lateral.npz` refitted on all eligible samples. The checked-in copy is a numeric Git LFS file.

The 82-segment reference drive supplied 51,782 moving, disengaged training rows, including 9,679 with replayed
intent. The ride informed feature and loss selection. On 50,324 frames at or above 1 m/s, mean absolute curvature
error times speed squared was 0.125 m/s² for master, 0.125 for plan-long and 0.065 for the fit. A yaw-only estimate
also scored 0.065. Holding current curvature at publication scored 0.052. Immediately before 78 steering starts
following a fixed wheel, the fit scored 0.059 against 0.136 for master and 0.097 for holding at inference.

Live intent covers lane changes. Turns and keeps in the paired replays come from retrospective labels.
Camera yaw perturbations in seven clips produced a weaker average steering response than master. The first second of
motion also had larger high-percentile requested steering steps. These measurements use frozen observations.
They cannot establish lane containment, recovery or closed-loop behavior on another drive.

# Model Y longitudinal imitation experiment

On this experimental branch the wheel-supervised fit controls gas and brakes by default on both supported Model Y networks. `live.py` selects the 150 ms forecast after model publication. That horizon comes from the training route's configured actuator delay. The fit receives the same filtered action and model timing used for training. Modeld skips the final 300 ms acceleration filter while the fit is active.

Plan-long still slows down early for what the plan shows ahead. Only that correction has a 50 ms filter, since it can switch on and off between frames. Plan-long must also agree before the car pulls away from a stop. The filtered plan-long path handles missing actions and warm-up. The fit needs 23 consecutive usable frames. A frame ID discontinuity, invalid timestamp or capture gap of at least 85 ms restarts the history. A malformed feature width or nonfinite feature or prediction clears the history. Cruise speed and the curve limiter still apply. Lead MPC runs for FCW and does not constrain acceleration.

This is an experiment for evaluation. The recorded drive used a different controller. Replaying its observations cannot establish how the fit responds when its own commands change the gap. The following-distance simulations exercise an independent lead response with synthetic acceleration requests and currently fail on this branch.

The rest of this page describes the offline fit and a read-only observer for the small driving model. The prediction goes directly to the review tool or stdout, with only the platform acceleration bounds of −3.5 and +2.0 m/s². No lead MPC, cruise, curve limiter, boost, jerk limiter or output filter alters the test signal. The observer has no publisher.

## Wheel-supervised fit

Use `wheel_fit.npz` from Git LFS for the current offline fit. It contains the numeric regression parameters and four exported tree ensembles. The older `weights.npz` belongs to the standalone observer. modeld loads `wheel_fit.npz` to control the car.

For offline inference, start from the repository root with the openpilot Python environment. Set `WORK` to a persistent, private directory and `ROUTE` to a route recorded with the original small model. Use a fresh directory for new data.

```bash
export PYTHONPATH=.
code=openpilot/tools/longitudinal_maneuvers/revanced
python "$code/extract.py" "$ROUTE" "$WORK/logs" --wheel-labels
python "$code/wheel_fit.py" "$WORK/logs/0000.npz" "$WORK/forecast.npz"
```

The output key `predictions` contains acceleration at 150, 350, 550 and 1000 ms in m/s². The first 22 rows lack history and are NaN. Use one contiguous recording per invocation. Inference uses the original model outputs only. Evaluate unseen sections using the cross-fit below, since the exported weights saw all eligible training frames.

For training, use an environment with openpilot, NumPy 2, SciPy and scikit-learn 1.8.0. The tree exporter reads scikit-learn’s internal node layout. Wheel extraction assumes the recorded Tesla Model Y CAN layout. Use a separate wheel archive from the same route. Supply the paired replays described below in `WORK`, or omit `--replays` for logged inputs only.

```bash
python "$code/wheel_labels.py" "$ROUTE" "$WORK/wheels.npz"
python "$code/train_wheel.py" "$WORK/logs" "$WORK/wheels.npz" "$WORK/results" --replays "$WORK"
python "$code/evaluate.py" "$WORK/results/predictions.npz"
```

Wheel pulses dominate below 0.65 m/s and the four-wheel speed average takes over by 1.7 m/s. The offline targets use 90 ms Gaussian smoothing and centered differentiation. Both the regression and trees receive the matching replay history. Each output combines 60% bounded regression with 40% bounded tree prediction. The five whole-segment folds each exclude a further minute on either side. The final fold trains on earlier segments only.

On one route, 60,457 disengaged rows qualified, including 5,438 replay histories. Held-out mean absolute acceleration error was 0.187 m/s², versus 0.268 for logged action and 0.231 for reconstructed plan-long. This route informed method selection. Steady moving acceleration error increased, and frozen observations cannot establish recovery from a closing-speed error.

## Earlier regression and observer

Run from the repository root with openpilot on PYTHONPATH and the openpilot environment active. Use a fresh private directory for each route. Keep logs and reports local.

```bash
code=openpilot/tools/longitudinal_maneuvers/revanced
python "$code/extract.py" "$ROUTE" "$WORK/logs"
OPENBLAS_NUM_THREADS=3 python "$code/fit.py" "$WORK/logs" "$WORK/results" --replays "$WORK"
python "$code/evaluate.py" "$WORK/results/predictions.npz"
python "$code/review.py" "$WORK/results/predictions.npz" "$WORK/review.html"
python -m pytest -q "$code/test_revanced.py"
```

Omit `--replays` for the logged-only comparison. `shadow.py` prints model timestamps and four future estimates in CSV format from live messaging. Pass `--master` when observing master logs. Plan-long publishes a modified desiredAcceleration, so the observer reconstructs the original smoothed action from actionAcceleration. Lateral lane nudging can still affect desiredCurvature. Never interpret this observer as a vehicle controller.

## Desire-conditioned examples

Run the xx Desires stage for selected segments with both road camera streams. Export labels using `labels.py PIPELINE ROUTE WORK SEGMENT...` in the xx environment. Use the same segment numbers for `replay_desires.py WORK SEGMENT...` with PyAV, OpenCV, ONNX Runtime and openpilot available. It expects the matching local rlog, narrow and wide HEVC files as `N.zst`, `N.n.hevc` and `N.w.hevc`. Verify the local driving_supercombo.onnx hash matches the route model before use.

The pipeline combines map-matched turns and keeps with lane-change labels from motion, lane crossings and signals. VisionTargets2 converts rising edges to desire pulses. Replay passes each pulse once on the corresponding video frame. FrameInfo subtracts 8 ms from end-of-frame time on this device. A paired control pass uses no pulses. Re-encoded video, different inference hardware and truncated state history prevent bit-for-bit reproduction. The replay starts up to 150 frames before the first pulse and ends up to 260 frames after the last pulse. Discard warm-up, timestamp mismatches, incompatible paths and segments with poor control agreement. The injected predictions replace features at matched rows. The future human action stays unchanged. The retrospective labels supply intent unavailable to a model that has no desire input.

## Earlier regression scope and interpretation

- Training uses valid small-model frames in drive with two seconds of disengagement on either side, including carControl checks. The ordinary path excludes blinker windows, lane changes and mismatches above four degrees between predicted and observed 1.5 s heading change. The replay path admits compatible labeled maneuvers. Heading agreement cannot detect every unobserved intention.
- Features include the smoothed action, pooled 3-D trajectories, lead predictions, road edges, lanes, desire and disengagement outputs, and available spreads. The logs carry position standard deviations but lack velocity and acceleration standard deviations. No route identifiers, elapsed time, manual acceleration, pedals or future observations enter the regressor.
- A three-frame causal average, differences over 0.2, 0.5 and 1 s, and continuous speed interactions feed a regularized residual regression. Context receives stronger shrinkage. A second fit downweights high residuals. These choices reduce sensitivity to isolated events without assigning maneuver-specific gains.
- Targets are carState.aEgo at 150 ms (the logged Tesla longitudinalActuatorDelay), 350 ms, 550 ms and 1 s after publication. This is a configured delay, not a measurement of actuator dynamics. The first head is the test action. CarState acceleration is estimated from speed and is not a pedal command.
- Five chronological folds have 20 s of separation on both sides. Each fold fits its own normalization and weights. Model selection used the same drive. The weights file is refit on all eligible rows. Scores come from the cross-fitted predictions. Reported maneuver errors are medians of each event's median absolute error. Categories can overlap. Lead labels are model probabilities, not verified object tracks.
- The reference recreates plan-long from the original smoothed action, inverting master smoothing and replaying the offset, historical boost, horizon and smoothing. It excludes downstream planner limits. Logged action and reconstructed plan-long use the original observations even for injected rows. Compare injected action separately.
- This is open loop. A low error can come from copying the human motion already visible in model outputs. Integrated errors reuse the human's subsequent observations. Neither measures speed recovery, collision avoidance, or behavior after the model changes its own inputs.
