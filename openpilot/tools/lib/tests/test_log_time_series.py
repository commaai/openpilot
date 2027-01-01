import numpy as np

from openpilot.cereal import log
from openpilot.common.test import OpenpilotTestCase
from openpilot.tools.lib.log_time_series import msgs_to_time_series


def controls_state(t, branch, saturated=False):
  msg = log.Event.new_message(logMonoTime=t, valid=True)
  lat_state = msg.init('controlsState').lateralControlState.init(branch)
  lat_state.saturated = saturated
  return msg.as_reader()


def accelerometer(t, branch):
  msg = log.Event.new_message(logMonoTime=t, valid=True)
  msg.init('accelerometer').init(branch).v = [t / 1e9] * 3
  return msg.as_reader()


class TestLogTimeSeries(OpenpilotTestCase):
  def test_columns_aligned(self):
    ts = msgs_to_time_series([controls_state(int(2e9), 'pidState'), controls_state(int(1e9), 'pidState')])['controlsState']
    assert all(len(v) == 2 for v in ts.values())
    assert ts['t'].tolist() == [1.0, 2.0]

  def test_nested_union_branch_switch(self):
    msgs = [
      controls_state(int(1e9), 'pidState', saturated=True),
      controls_state(int(3e9), 'torqueState', saturated=True),
      controls_state(int(2e9), 'pidState'),
    ]
    ts = msgs_to_time_series(msgs)['controlsState']
    assert all(len(v) == 3 for v in ts.values())
    assert ts['t'].tolist() == [1.0, 2.0, 3.0]
    assert ts['lateralControlState/pidState/saturated'].tolist() == [True, False, None]
    assert ts['lateralControlState/torqueState/saturated'].tolist() == [None, None, True]

  def test_top_level_union_branch_switch(self):
    msgs = [accelerometer(int(1e9), 'acceleration'), accelerometer(int(2e9), 'gyro'), accelerometer(int(3e9), 'acceleration')]
    ts = msgs_to_time_series(msgs)['accelerometer']
    assert all(len(v) == 3 for v in ts.values())
    assert np.array_equal(ts['acceleration/v'][0], [1.0] * 3)
    assert ts['acceleration/v'][1] is None
    assert np.array_equal(ts['gyro/v'][1], [2.0] * 3)
    assert ts['gyro/v'][0] is None and ts['gyro/v'][2] is None
