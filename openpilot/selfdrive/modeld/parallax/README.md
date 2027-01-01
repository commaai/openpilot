# Parallax Personal v3.10.4

## Changes in v3.10.4

- Side view: the head reads two 80x80 strips of the wide camera, 28 to 58 deg left and right, at its 8 history slots (now,
  0.5, 1, 1.5, 3 s, 15, 40, 80 m back). modeld cuts the strips from the wide camera buffer and encodes them while the GPU runs
  Big (6.4 ms p99 on one core of a comma four, measured on the rack: cut 2.1 ms, encode 4.4 ms); the head reads 50 extra cells
  per slot (+0.4 ms). The cut maps the camera's limited-range luma to full range, as the training video decode does. Without
  the wide camera the slots read the tokens of black strips; a frame whose encode was skipped takes the tokens of the newest
  frame up to 0.2 s older.
- Personal v3.10.4: the v3.10.3 recipe (all of the driver's rows, microphone input) trained together with the side view.

## Changes in v3.10.3

- Personal v3.10.3: microphone input. The head hears the last 1.6 s of `rawAudioData` as 16 steps of 100 ms (64 log-mel bands, mean and max) and reads them like its memory slots. Steps that overlap one of openpilot's own sounds are masked; no audio gives exactly the head without it. V4 reads audio when its weights carry audio weights.

## Changes in v3.10.2

- Personal v3.10.2: trained on all of the driver's rows (the rows held out for validation are now in the weights).

## Changes in v3.10.1
- Personal v3.10.1: trained with one more daylight drive.

## Changes in v3.10

- Training inputs match the car: the fleet rows use the driving model's plan of the current frame, and the fleet and personal rows use motion tokens and history slots made by the car's own runtime code.
- Recovery training: the rows after the driver's takeovers are made by the car's own runtime code (motion tokens, history slots by the car's slot rule), with the label-leak fix.
- Rows 7 to 15 s before an engagement are masked in training.
- Runtime slot rule: history slots step back 4 frames at a time from the source frame and a frame may serve several slots; the summary memory stores frames with frame id % 4 == 2.
- Lane changes start from 3.0 m/s (6.7 mph), the lowest speed of the lane changes in the training labels.

This build uses a twice-as-wide head trained on the 20-hour fleet set (68 drivers, 142,802 kept rows, driven outputs weighted 4x), then fine-tuned for 950 steps on the personal rows at learning rate 3e-4, seed 43. Training targets the steering request implied by the measured wheel angle 250 ms later. A third output learns the curvature of that same wheel target. Below 3 m/s the car steers from this curvature output, above 5 m/s from yaw rate divided by speed, and it blends linearly between the two. The driving model receives lane-change requests from the stock helper. The fit also sees the raw blinker history and the traffic side (`driverMonitoringState.isRHD`, 0 for left-hand drive). Motion inputs use robust scaling. The normalization and occupancy moments are fit on the kept fleet rows, the Stage 3 projection on the fleet training rows. The standalone replay CLI writes diagnostic forecasts.

## Active modeld test

Run the focused regression in an openpilot development checkout with its normal submodules and native libraries built.

```sh
python -m pytest -q openpilot/selfdrive/modeld/parallax/tests/test_modeld.py
```

The fast test uses generated Big output rows. It exercises the actual modeld parser, message builders and action selection and checks that both controls replace the fallback only after warm-up. It requires no recorded route, network model file, physical camera or vehicle.

With Chestnut, modeld drives with Parallax Personal v3.10.4 by default. It loads `models/big_driving_parallax_tinygrad.pkl` (set `PARALLAX_V3_MODEL` to use another path) in place of the stock Big graph. The compiled graph must match SHA-256 `878e30aee913f0a35290feb86d0073cb3fd31aee6df7f92b7d68837baeec82cb`, checkpoint, schema and output dimensions. An ONNX file cannot be substituted for the compiled graph. Keep the stock Big and warp artifacts available. Missing or incompatible artifacts load the stock Big model and the old action path. A valid matched camera pair, calibrated pose and measured vehicle inputs are required. Missing or discontinuous inputs cause a fresh warm-up, and the old action is used until it ends.

## V4 head (switch, off by default)

The V4 head does not read Big's plan or lane lines. It reads Big's vision, the history slots, its own motion and the lamps
(heads/v4.py, context/v4.py). Turn it on with `echo -n 1 > /data/params/d/ParallaxV4` and restart openpilot; `echo -n 0` turns it
off. modeld reads the param once at start. If the param cannot be read or V4 does not load, modeld uses the current head. A new
weights file of the same kind (heads/parallax_v4.npz with its SHA-256 in heads/parallax_v4.json) replaces the current one without code
changes. The V4.1.0 weights were trained on the car's own inputs (slot timing), on the driver's normal manual
driving and on all of his takeovers whose V4 inputs match the car's (the recovery stage). At a stop the curvature output is trained
to his wheel's curvature 250 ms later. V4 also reads the side view: the same wide camera strips and tokens as v3.10.4 at its 8
history slots, as extra look cells. A slot frame without tokens has its side cells masked, so without the wide camera V4 runs
without side cells. V4 also hears the microphone the same way as v3.10.4. V4.0.5 added a memory of the recent past: the
vision grids of the 16 frames 0.4 ... 6.4 s back, read with the current grid; the car keeps exactly the frames and the PCA table that
training used (both come from the weights). It also reads the blinker history: left / right at the recent and far history times and
distances, and the time and distance since each lamp was last on, from the car's own blinker. The memory and the curvature output are
trained from the fleet stage up. The V4 plan for the UI is a 6 s time plan.

V4.1.0 reads no car-motion input: its motion tokens (speed, speed change, heading change, now and 0.5 / 1 / 1.5 s back) are set to
their training mean on the car exactly as in training (ctx.motion_mask in the weights), and the head learns the car's motion from the
camera as an extra output. It also reads the blind-spot lights with the same history as the blinker. Known cost against V4.0.7 on
held-out drives: accel error about 0.25 vs 0.14 m/s², more go than the driver at stop lines (+0.30 m/s² on average), and a later
turn-in (+136 vs +115 ms); launch timing is earlier (+101 vs +385 ms).

V4.1.1 is V4.1.0's recipe trained on more of his takeovers: those of the newer drives (63 to 6c), cases whose car inputs were
rebuilt, and each takeover moment once. Its inputs, outputs and settings are the same as V4.1.0's.

V4.1.2 trains on the same recipe with more of his takeovers, more of them with the car's inputs, each takeover
moment in one fold, the side strips of the takeover rows at the camera's full brightness range as the car reads them, and the blinker
held on where his early cancel would show the car a blinker it does not have.

V4.2.0 trains the side view in the fleet stage too, adds his takeovers of the drives of 2026-12-20 (69 to 72), and adds a content
read of the image cells (read_* weights): four saliency heads score every early and side cell from the cell itself and read them at
a low temperature, and a per-channel max takes the strongest cell of the newest two slots (forward, left strip, right strip). The
result is added to the root before the first decode. Its other inputs, outputs and settings are V4.1.2's.

V4.2.1 is V4.2.0's recipe trained again with the takeovers of the drives of the evening of 2026-12-20 (74 to 79), with gradient
clipping in both stages (5 times the median gradient norm of the last 200 steps).

V4.2.2 keeps V4.2.1's base stage and trains its personal stage again with the takeovers of the drives up to 7c of
2026-12-20, the long highway drive 7a among them.

- V4.2.5: V4.2.2's recipe and bases; his normal rows from release r2v-aP (+9,897 rows of his trip driving, drives 60-84), takeover set m7.

- V4.2.6: V4.2.5's recipe and bases; takeover set m10 (+116 cases over m7: drive 83's highway corrections, 87, 88, 8d), logged blinker inputs, creep labels off.

- V4.2.8: V4.2.6's recipe, base and trainer (W_r17); takeover set m11 = m10 + 108 new highway takeover cases (> 25 m/s; drives 8d, 90, 97, 9a; 75 with V4 rows), their side strips and audio masked.

- V4.2.9: V4.2.7's recipe, base and data (r19e: r2x-a1, takeover set m9t, rq2; audit fixes) with a fixed takeover share of 1/3 per batch in the personal stage (V4_BATCH_PLAN takeover=0.33,normal=0.67).

- V4.2.10: V4.2.9's recipe on data rebuilt by the one builder (every drive so far: his manual driving, car-assist driving left out, and all his takeovers), long-standstill rule in the personal stage only, fleet base rows at vision age 1 with a fixed US share of 0.5.
- V4.2.11: V4.2.10's recipe on the rebuilt data with the newest drives and takeovers added.
- V4.2.12: V4.2.11's recipe and drives on data made again by the builder (heading labels from the localizer's turn rate, takeover label fixes, Big's features with a warm start); the request examples (reverse, engaged blinkers) are on in both stages at loss weight 0.1.
- V4.2.13: V4.2.12's recipe and data with the map as an input: a picture of the roads, the route and the next road change up to 400 m ahead, and the
  distance, kind and angle of the next two road changes and the speed limits (navinput.py, made by navigation/mapsd). No map (Navigation Alpha
  off, no route, no fix, off the route) = these weights without that input.
- V4.2.14: V4.2.13's recipe with the newest drives and takeovers added, the map in both stages (a quarter of the rows without a map, a quarter with
  the roads alone), a small loss that draws the map back from its features, and the map around the car's own GPS place with its course up, also in a lot and without a destination (mapinput.py), and a picture network
  that lives: V4.2.13's gave the same feature for every picture, so that head read only the numbers. No map (Navigation Alpha off, no fix, no tiles) =
  these weights without that input.
- V4.2.15: V4.2.14's recipe with the newest drives and takeovers added, the side view's own net for the newest slot (below; it is told which side it
  sees), and the gas / brake and steering requests read from the head's own plan (`request_path.*`).
- V4.2.16: V4.2.15's recipe and data plus fleet moments with someone or something in the way in both training stages, and side pictures as raw pixels
  (`side_new.raw`).
- V4.2.17: V4.2.16's recipe plus fleet moments in parking lots in both training stages, and a path that holds the car's real speeds
  (`plan_own_speed`); the car takes the plan's own error at now off again.
- V4.2.18: V4.2.17's recipe plus recovery labels: in the 3 s before a steering takeover the path leaves the car's line at once and comes back
  gently onto the line driven after it; in bends these labels ask on average for no more and no less turn than the model did without them.
  The weights are the mean of the last 150 updates of the fine-tune.
- V4.2.20: trained from the start on data with the wrong rows out. Its fine-tune: the path recovery of V4.2.18 with the bends made even left and right
  against the road's own turn, 8 rows of each batch in a normal lane change (V4.2.19), the mean of the weights of the last 150 updates.
- V4.2.22: one small net of our own sees one strip across the wide camera, 58 deg left to 58 deg right, in place of the two side pictures. Trained from the
  start on data with corrected labels at low speed; the path recovery is that of V4.2.20. The place on the route moves on by the metres driven: a sharp corner
  does not lose the route any more.
- V4.2.23: the recipe of V4.2.22, trained from the start on release freeze20261225b: 144 more one-minute segments of the owner's driving by hand
  (2.4 h). Two trainings with different starts were made for the car and compared; this is one of them.
- V4.2.24: the driver camera is an input. A small net of our own sees the car's windows in it (five cut-outs: both front side windows, both rear side
  windows, the rear window), now and up to 6 s back. In training everything but the glass came from another drive, so it cannot learn from the driver. Without a
  driver camera picture the model drives as before. The strip across the wide camera was also trained to find lane lines, road edges and the path. Trained on the
  data of V4.2.22 (release freeze20261224d), so without the 2.4 h that V4.2.23 added.
- V4.2.25: the net and the inputs of V4.2.24, trained on the data of V4.2.23 (release freeze20261225b), so with the 2.4 h that V4.2.23 added.
- V4.3: the weights of V4.2.25, unchanged. New is the Reality View (reality/README.md): a picture of the street around the car, drawn from the vision features.
- V4.3.1: the recipe of V4.2.25, trained from the start on release freeze20261226a, which has newer drives with 144 more takeovers. The stretches that serve
  as tests are left out.
- V4.4.0: the first model that also practised in Shim, the simulator. It goes on from V4.3.1 (the model to go back to): the model drives alone in scenes built
  from real drives, and at every moment the teacher shows the way back to the driver's path and speed. In each batch these lessons lie beside the ordinary
  driving and the takeovers. Same net and inputs.
- V4.4.1: the second round of practice in Shim. It goes on from V4.4.0. The teacher now steers back the way the driver does, and there are more lessons at speed:
  slowing down, stopping, a slower car ahead, fast bends. One row in five is such a lesson. Same net and inputs. The model to go back to is V4.4.0.
- V4.4.3: two rounds of practice in Shim, from V4.3.1 again. 966 new practice drives (668 by V4.3.1, 298 by the first round's model) lie beside the earlier 1,228, 63 of the places are new, and the
  lessons are drawn evenly over speed and left and right. One row in three is a lesson. The blinker input stays on up to 3 s longer after some lane changes. Same net and inputs. The model to go back to is V4.4.1.
- V4.4.4: one round of practice in Shim, fresh from V4.3.1. 3,391 practice drives at 539 places, all driven by V4.3.1 (V4.4.3 had 2,194). Of the lessons 30 % are very hard moments, 30 % medium, 30 % everyday hard ones and 10 % normal driving, each spread over the kinds of moment, left and right, day and night. New: more people at night, parking lots, gaps in traffic. Same net and inputs. The model to go back to is V4.4.3.
- V4.4.5: the owner's drives until 2026-12-28 (143 drives), then two rounds of practice in Shim. Round 1: that model and V4.3.1 drive, 1,287 drives at 598 places. Round 2: the model trained on round 1 drives, 657 drives at 587 places. This
  model starts from the model before round 1 again and learns from both rounds, half and half, so that what round 1 overdid is corrected. By day the practice has the driver camera's windows. Levels of the lessons as in V4.4.4. Same net and inputs
- V4.4.6: V4.4.5 trained on for 500 steps (1,904 in all), from its own weights, on the same rows and the lessons of the same two rounds of practice, in another order. The rate runs down once more over the last
  third of V4.4.5's own curve. Nothing else is new. Same net and inputs
- V4.4.7: from the fine-tuned model of V4.4.5 again, two new rounds of practice in Shim, about 1,480 drives each, the same drives in both: the first driven by V4.4.6, the second by the first round's net. No drive of
  an older net. Practice counts as much as the owner's takeovers. In a third of the turns the teacher takes over only 8 to 12 ft beside the path; turns out of a stop begin before the stop; at 33 places the other
  cars come at another time. Same net and inputs
- V4.4.8: Fine-tune DC1230a plus three rounds of practice in Shim (r449), on top of the same base as V4.4.7. The practice was driven after two Shim faults were mended: the stale steering while the teacher drove, and the swerve when the model got the wheel back

The side view's net (weights with `side_new.*`, vision/sidenet.py): the newest history slot reads three pictures of each side strip (now, 0.5 s and
0.2 s before) through a net of its own, which gives the head a root term and that slot's look cells. It runs on the comma's own GPU in a process of
its own. modeld sends the number of a frame and reads the answer in the next frame, whose forecast reads that frame. The process reads that frame of
the wide camera and cuts the pictures: modeld's own core has no time for it. modeld has 50 ms for a frame, and its work after the start of Big on the
Chestnut decides how long it takes, not the Chestnut. So a second thread adds the last Big row and makes the audio features while modeld's own uploads
the pictures (modeld.Ahead). Rule for every version: 20 minutes warm on a comma four, with the car's other programs, at most 44.4 ms for the whole
loop (the car itself needs 3 ms more) and no skipped frame after the first minute. Without an answer in time the
head reads the last one for up to 0.2 s, then runs without a side view. The older slots keep the small encoder. Weights without `side_new.*` run as
before.

## Quick start

Use the openpilot Python environment from the repository root. The NumPy policy and its tests need no camera files. The CLI additionally imports ONNX Runtime. Reference checks used NumPy 2.4.3, ONNX 1.20.1 and ONNX Runtime 1.27.0.

```sh
python -m unittest openpilot.selfdrive.modeld.parallax.tests.test_head openpilot.selfdrive.modeld.parallax.tests.test_runner
python -m openpilot.tools.replay.parallax_replay --help
```

This smoke check generates 36 synthetic inputs in a new directory. It exercises decoding, feature history, both heads and the local results file. Its values have no driving interpretation.

```sh
mkdir parallax-smoke
python - <<'PY'
from pathlib import Path
import numpy as np
from openpilot.selfdrive.modeld.parallax.vision.taps import WIDTH

folder = Path('parallax-smoke')
frame = np.arange(36, dtype=np.int64)
with (folder/'state.npz').open('xb') as stream:
  np.savez(stream, frame_id=frame, timestamp_ns=frame*50_000_000, speed=np.full(36, 8.5),
           curvature=np.zeros(36), left=frame > 27, right=np.zeros(36, bool))
with (folder/'rows.npy').open('xb') as stream:
  np.save(stream, np.zeros((36, WIDTH), np.float32))
PY
python -m openpilot.tools.replay.parallax_replay parallax-smoke/state.npz parallax-smoke/results.npz --rows parallax-smoke/rows.npy
```

Expect six ready forecasts. Use the `ready` mask when reading results. The first 30 consecutive motion samples after reset have no prediction. These rows use NaN for numeric requests and −1 for the source frame. The simulator supplies 100 ordinary warm-up exposures, so it has predictions before takeover. An optional contiguous, earlier `prefix` advances only visual and historical context.

## Packed camera replay

Obtain the original Big ONNX export for checkpoint
`f22e06e5-3b3f-48d2-a6b9-2f32dc20e707/56320/96459b27-133d-440c-9c50-3eb0f95bcb58/32768`.
The original source SHA-256 must be
`566a4f637f27abb7aed1a952f30f713ff272d2662d2ace89dd924a7fe0e8a905`.
This base graph is external. The standard small driving model and compiled Big binaries lack the required internal tensors. The exporter checks the pinned Big checkpoint, graph checksum, and packaged projection, then adds read-only taps without changing recurrent outputs.

```sh
python -m openpilot.selfdrive.modeld.parallax.vision.export big_driving_supercombo.onnx parallax.onnx
python -m openpilot.tools.replay.parallax_replay state.npz results.npz --images packed.npy --graph parallax.onnx --inputs inputs.npz
```

The reference export has SHA-256 `76605ef686346799471022ad69fb1cb5774ab46a82c5c3559cf09c362c6015be`.
Use a new filename for each export and results file. Keep one continuous stream per invocation. Supply NumPy numeric arrays without object data.

| File | Fields |
| --- | --- |
| state.npz | Equal-length vectors `frame_id`, `timestamp_ns`, `speed` in m/s, `curvature` in 1/m positive right, `left` and `right` current blinker switches. Optional Boolean `prefix`. |
| packed.npy | N × 2 × 6 × 128 × 256 uint8, one model-ready narrow and wide YUV pair per tick, in that order. |
| inputs.npz | `pulse` N × 8, `action` N × 2, `traffic` N × 2. Omit this file if the fields are in state.npz. |
| rows.npy | Alternative input of N × 22,040 float32 values, one unparsed, augmented Big row per tick. |

Blinker switches feed causal signal history. Big receives the actual one-frame rising-edge desire pulse from the caller, or eight zeros. A held switch does not imply a pulse. Use the observed action times and traffic convention. The reference replay used lateral and longitudinal action times [0.37651372, 0.525] s and traffic [1, 0].

## Stream contract

- Instantiate `CameraRunner` from `pipeline` with a `vision.replay.Replay` instance for packed images. Call `reset()` at boundaries. Duplicate, decreasing or malformed samples clear both states and raise an error. A positive frame gap or an interval outside 35–65 ms clears both before that frame. For precomputed rows, the producer must reset the recurrent network at those same boundaries.
- `ParallaxRunner.step_output` takes frame ID, timestamp, measured speed and curvature, the two current lamp states and the augmented row. Its plan and lane metadata are current. Visual features and the transformer summary are delayed by three exposures, nominally 150 ms. The packaged weights are Personal v3.10.4, seed 43, without averaging.
- The six outputs are mean acceleration and yaw rate in degrees/s over 0.5 s, curvature as 2 x degrees/m, then rightward displacement, speed change and heading change in degrees over 2 s. The acceleration request is the acceleration output clipped to −3.5 through +2 m/s². The longitudinal planner applies the curve-speed limiter once, the same as for the stock model. The curvature request is yaw rate in radians/s divided by speed with a 1 m/s floor above 5 m/s, the curvature output below 3 m/s (also at a standstill), and a linear blend of the two between. The stop bit comes from the existing `should_stop` helper, separate from any vehicle brake latch.
- The head also predicts the driver's own path: x, y, speed, acceleration and heading at 0.25, 0.5, 1, 1.5, 2, 3, 4 and 6 s (`Forecast.plan`). A branch on the head's last latent predicts it. It was trained on the detached latent, so the six outputs above are the same as without it. modeld publishes it moved to Big's plan point as `modelV2.parallaxPlan`. The onroad UI and the curve slowdown (`curve_speed.py`) read that field. The UI draws it instead of Big's path and draws Big's path when the field is empty or invalid.
- `Forecast.as_action()` returns a field mapping for an offline action builder. No automatic fallback or activation is installed. The caller owns the camera transforms, timestamps, raw signal observations and desire edge generation. Application startup, hardware compilation, compute scheduling, actuator delays and deployment safety are outside this replay. Row timings exclude Big inference. Packed timings include CPU inference and exclude image preparation.

## Scope of the hardware measurement

A separate isolated comma four benchmark used AGNOS 20.6. This branch targets AGNOS 20.8. It ran a compiled Big graph, a 1344 × 760 identity warp of synthetic NV12 fixtures, transfers, decoding, context, three heads and the curve limiter. The CLI above instead uses prepacked inputs and ONNX Runtime for its image mode.

The compiled benchmark took 10.648 s to load and 1,237.318 ms on the first call. All 259 subsequent calls were under 50 ms. Across 160 frames after 100 warm-up ticks, median latency was 42.191 ms, p95 was 44.515 ms, p99 was 44.736 ms and the maximum was 44.825 ms. These figures exclude real camera acquisition, upstream signal processing, messaging and controls. They do not establish sustained live performance or compatibility with the target OS. No live driving service ran as part of the benchmark.

## In-memory camera and controller checks

The fast tests include generated model outputs and an A/B comparison of captured controller messages. They exercise the longitudinal planner, controls and the Model Y controller. The transport captures serialization in process. No interface to a physical car is opened.

```sh
python -m pytest -q openpilot/selfdrive/modeld/parallax/tests
```

For the optional camera test, use the augmented ONNX export described above and a CPU warp generated locally by the matching tinygrad checkout. Only use a trusted locally built warp file, since its format is a Python pickle. Set the environment in the shell used for this test.

```sh
export DEV=CPU:LLVM
export PYTHONPATH="$PWD:$PWD/tinygrad_repo:$PWD/opendbc_repo:$PWD/msgq_repo"
python tinygrad_repo/examples/openpilot/compile_warp.py --frame 1344,760,1408,768,384,1622016 --warp-to 512x256 --layout yuv420 --frames 2 --output cpu-warp.pkl --benchmark-runs 1 --retargetable
python -m openpilot.selfdrive.modeld.parallax.tests.camera_replay parallax.onnx cpu-warp.pkl
```

The camera test generates 40 pairs of moving patterns by default. For an external test sequence, append `--images packed.npy --inputs inputs.npz`. Supply at least 40 pairs and include `speed`, `curvature`, `left`, `right`, `pulse`, `action` and `traffic` in the NPZ. This smoke check assumes a continuous 20 Hz sequence. The fixture embeds the packed pairs in full-size NV12 buffers, runs the identity warp and compares every recovered byte. The host adapter reuses ModelState input packing, recurrent queues, the production output parser and the action selection function. It substitutes CPU ONNX Runtime for the compiled AMD inference. This excludes physical camera acquisition and online calibration.

The last ten frames must select V3. Any fallback after the first 30 fails the test. Expect 100 steering and 50 longitudinal messages captured in memory. The default generated pattern tests the connection between components. Evaluating driving behavior requires separate scenarios.
