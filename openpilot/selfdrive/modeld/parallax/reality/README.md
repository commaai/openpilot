# Reality View
The street around the car from behind and above, drawn by a small net from what the driving model sees. It is only a picture: nothing here steers or brakes.
Settings, developer, "reality view". On by default. The change takes effect when openpilot starts driving again.

- modeld copies the vision features of each frame to shared memory (memory.py), after the driving output is sent.
- realityviewd.py is a process of its own on the comma's GPU, last in its queue, and never in the first part of a frame of modeld. Every
  minute the log says how it goes: "reality view pictures". When it fails or the
  memory gets short, or modeld falls back to the small model on that GPU, it ends, and the screen shows the camera until the next drive. It keeps a memory of
  the street (net.py, look) and draws it from the place the screen asks for (draw), our own car with its lit lamps too.
- the net's programs come with it: programs_KEY.pkl.zst, KEY from programs.py key(). To make them takes 7 minutes on a parked comma. After a change of net.py, lens.py,
  pose.py, view.npz or tinygrad they do not fit any more. Then let a comma with the car off make its own (/data/reality_view/KEY.pkl), compress that file with
  zstd -19 and put it here in place of the old one, or every car makes its own first, and shows the camera until then. test_reality.py checks that they fit.
- a picture shows the car where it was 1.6 s ago (memory.py BEHIND): by then the street there has been seen from closer by. Pictures are drawn all the time, and the
  work of each look is spread over 1.2 s beside them (realityviewd.py, Order).
- the screen (selfdrive/ui/mici/onroad/reality_view.py) gets about 4 pictures a second. In between it moves the last one itself, about 18 times a second, with the
  car (cameraOdometry) and with the finger, as if all of it lay on the road. It draws the path and the map of the same moment on it. While engaged the path is
  green, and yellow, orange and red where the plan slows down. A swipe turns the view, up or down lifts the camera.
- night.py: makes the pictures of a dark street brighter, after the net.
- lens.py: where things are in the wide camera's picture, for the live calibration.
- view.npz has the weights of the net and its tables. To change the net, exchange this file.

## Credit
The gray car in the picture was learned from "2021 Tesla Model Y" by tonielpro520,
https://sketchfab.com/3d-models/2021-tesla-model-y-59e2ead369984b1a85c800ff6cf6789d, licensed under
Creative Commons Attribution 4.0 (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).
Changes: painted gray, lamps that light up, drawn to pictures with our own light and shadow, learned by a net.
