"""The settings a package runs with, from the package's own code and weights: the history lists of the one index module, the grid
age the car reads, and the choices its weights carry (past count / stride, lamp-history width, motion inputs, side view, microphone,
plan points, heads). The push gate compares them with the settings the fit wrote (train_settings.json in the manifest)."""
import numpy as np

from .context import indexes

INDEX_KEYS = ('PAST_FRAME_STEP', 'PAST_STORE_COUNT', 'SLOTS_S', 'SLOTS_M', 'CELL_SLOTS_S', 'CELL_SLOTS_M', 'LAMP_FRAMES_BACK',
              'LAMP_METRES_BACK', 'MOTION_TICKS', 'LABEL_AHEAD', 'COLD_START_FRAMES', 'MEMORY_STEP', 'MEMORY_PHASE')
# the shipped heads, by the first weight of each
HEADS = (('plan', 'plan_head.3.weight'), ('blinker', 'blink_head.3.weight'), ('reverse', 'reverse_head.3.weight'),
         ('lane', 'lane_head.3.weight'), ('lead', 'lead_head.3.weight'))


def motion_inputs(weights):
  """'all' (no ctx.motion_mask), 'none' (every motion column removed) or 'speed_now' (only the newest point's speed)"""
  if 'ctx.motion_mask' not in weights:
    return 'all'
  mask = np.asarray(weights['ctx.motion_mask'][0])
  if not mask.any():
    return 'none'
  keep = np.zeros_like(mask)
  keep[0, 0] = 1.
  if np.array_equal(mask, keep):
    return 'speed_now'
  raise ValueError('Unknown Parallax motion mask')


def request_read(weights):
  """which read of the plan the weights hold: 'index' (the accel .25 s ahead) or 'average' (the speed change over the next .5 s)"""
  column = int(np.flatnonzero(np.asarray(weights['request_path.weight'])[0, 0])[0])
  return {3: 'index', 7: 'average'}[column]


def package_settings(weights):
  """the settings of a V4 package from its weights (heads/v4.weights()) and the index module"""
  out = {k: np.asarray(getattr(indexes, k)).tolist() for k in INDEX_KEYS}
  past = 'ctx.past_count' in weights
  out.update(car_grid_age=int(indexes.SOURCE_LAG),
             heads=sorted(['action'] + [name for name, key in HEADS if key in weights]),
             past_count=int(weights['ctx.past_count'][0]) if past else 0,
             past_stride=int(weights['ctx.past_stride'][0]) if past else 0,
             lamp_width=int(weights['signal.embed.weight'].shape[2]) - 5 if 'ctx.lamp_hist' in weights else 0,
             motion_inputs=motion_inputs(weights),
             side='side_cell.weight' in weights,
             side_net='side_new.root.weight' in weights,
             audio=any(k.startswith('audio.') for k in weights),
             plan_horizons=np.asarray(weights['plan_horizons']).astype(float).tolist() if 'plan_horizons' in weights else [])
  if 'side_cabin.root.weight' in weights:
    out['driver_camera'] = True
  if 'request_path.weight' in weights:   # the requests are read from the plan; a head without it has two outputs of its own
    out['request_path'] = request_read(weights)
  if 'plan_own_speed' in weights:   # the plan holds the real speeds; a plan without it holds the change from the measured speed
    out['path_speed'] = 'own'
  return out
