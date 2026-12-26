"""The history indexes of every Parallax input: the ONE definition. The car's contexts, the heads, the trainers, the row and store
builders and the pipeline's checks import these names; no other file holds a copy of these lists (tests/test_indexes.py).

Time is in camera frames (RATE per second) or seconds, distance in metres along the driven path. An input that reads another set on
purpose has its own name here."""
import numpy as np

RATE = 20  # camera frames per second (the context's tick)
TTL = 300.  # s of history the context keeps

# memory slots and every distance look-back: 3 / 8 / 20 s back and 15 / 40 / 80 m back
SLOTS_S = np.array([3., 8., 20.])
SLOTS_M = np.array([15., 40., 80.])
SLOT_SLACK_S = .215  # a time slot reads a row up to this much older than its look-back
SLOT_SLACK_M = 8.  # a distance slot reads a row up to this much further back
MEMORY_STEP = 4  # memory rows: every 4th camera frame (5 Hz) ...
MEMORY_PHASE = 2  # ... at frame_id % MEMORY_STEP == MEMORY_PHASE, as the training taps
MEMORY_WARM = 136  # ticks before a memory row can fill a slot

# the vision grid the head reads is SOURCE_LAG frames older than the newest frame: 1 = the newest grid the head step has when it
# starts (begin() runs while the GPU runs this frame's Big model). A skipped (bridged) source frame is never read as a new one: the
# next older real frame is read instead (the context keeps SOURCE_LAG + 2 views for this)
# TODO: always read the latest vision frame. The training rows read the newest stored grid (0 or 2 frames old) because the fleet
# grids are stored every 4th frame. Store the grid at every frame, train every row at one age, and set this to that age. Age 0 on
# the device needs the head step split around the Big model run.
SOURCE_LAG = 1
DECISION_TICKS = 3  # the pose bank's decision time: this many ticks after the tick

# motion tokens: the head reads the tokens 1.5, 1.0, 0.5 and 0 s back (ticks into the token history)
MOTION_TICKS = (30, 20, 10, 0)
DV_TICKS = 20  # speed change over 1 s
DH_WINDOW, DH_LAG = 27, 6  # heading change over the ticks DH_WINDOW - 1 .. DH_LAG back

# history cell slots (pose bank): now, 0.5 / 1 / 1.5 / 3 s back and the distance look-backs SLOTS_M
CELL_SLOTS_S = (0.5, 1., 1.5, 3.)
CELL_SLOTS_M = tuple(float(m) for m in SLOTS_M)
SLOT_STRIDE = 4
SLOT_KEEP_S, SLOT_KEEP_M = 10., 200.  # a frame older than both is forgotten: no slot reads it, unless the car first backs up for more than 100 m
SIDE_PAST = 10  # the older side strip: frames before the slot frame (training: strips.PAST)
SIDE_LOOKS = (0, SIDE_PAST, 4)  # the pictures of the newest slot's own net (vision/sidenet.py), frames before the slot frame
SIDE_REUSE = 4  # frames: a slot frame without tokens reads the newest tokens up to 0.2 s older
SIDE_KEEP = 24  # frames of strips kept: the source frame lags the newest by SOURCE_LAG, plus SIDE_PAST and a bridge

# lamp (blinker) history: now and every 0.2 s to 6.2 s back, 8 and 20 s back, and the distance look-backs SLOTS_M
LAMP_RECENT_STEP, LAMP_RECENT_COUNT = 4, 32
LAMP_FAR_S = np.array([8., 20.])
LAMP_FRAMES_BACK = np.concatenate([LAMP_RECENT_STEP * np.arange(LAMP_RECENT_COUNT), LAMP_FAR_S * RATE]).astype(np.float64)
LAMP_METRES_BACK = SLOTS_M
LAMP_CAP_S, LAMP_CAP_M = 60., 500.  # time / distance since the lamp was last on: capped here (never on = the cap)
LAMP_ROWS = int(TTL * RATE) + 8  # lamp rows the car keeps (no look-back reads older rows)

# rich memory: past grids every PAST_FRAME_STEP x past_stride frames back from the source frame (count and stride: the weights); the
# training stores hold PAST_STORE_COUNT of them (0.2 ... 6.4 s), a 1 Hz tail at PAST_TAIL_S (diagnostic) and the targets of the
# training-only future-grid output at FUTURE_FRAMES ahead
PAST_FRAME_STEP = 4
PAST_STORE_COUNT = 32
PAST_TAIL_S = np.arange(7, 31)
FUTURE_FRAMES = np.array([20, 40])

# Big's cold start: its first COLD_START_FRAMES frames after a (re)start carry no vision input (the t-4 image is still the zero
# queue); no slot, past frame, store or row reads them
COLD_START_FRAMES = 4

# labels: the action targets lead the row by this many frames (250 ms)
LABEL_AHEAD = 5
