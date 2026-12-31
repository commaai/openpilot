import unittest
from unittest.mock import MagicMock, patch

from openpilot.selfdrive.locationd import locationd
from openpilot.selfdrive.locationd.locationd import (
  HandleLogResult,
  MSG_INVALID_LIMIT,
  MSG_INVALID_RECOVERY,
  update_msg_invalid,
)


class _StopLoop(Exception):
  pass


class _FakeSubMaster:
  def __init__(self, ticks: list[tuple[bool, bool]]):
    # Each tick is (all_checks, cam_odo_valid); carState and extrinsicsCalibration are valid when all_checks is True.
    self._ticks = ticks
    self._idx = -1
    self.updated = {'carState': False, 'extrinsicsCalibration': False, 'cameraOdometry': False}
    self.valid = {'carState': False, 'extrinsicsCalibration': False, 'cameraOdometry': False}
    self.logMonoTime = {'carState': 0, 'extrinsicsCalibration': 0, 'cameraOdometry': 0}
    self._data = {'carState': object(), 'extrinsicsCalibration': object(), 'cameraOdometry': object()}
    self._all_checks = False

  def __getitem__(self, key: str):
    return self._data[key]

  def update(self) -> None:
    self._idx += 1
    if self._idx >= len(self._ticks):
      raise _StopLoop
    all_checks, cam_valid = self._ticks[self._idx]
    self._all_checks = all_checks
    t_ns = (self._idx + 1) * 50_000_000
    self.updated = {'carState': True, 'extrinsicsCalibration': True, 'cameraOdometry': True}
    self.valid = {'carState': all_checks, 'extrinsicsCalibration': all_checks, 'cameraOdometry': cam_valid}
    self.logMonoTime = {'carState': t_ns, 'extrinsicsCalibration': t_ns, 'cameraOdometry': t_ns}

  def all_checks(self) -> bool:
    return self._all_checks and all(self.valid.values())

  def all_valid(self) -> bool:
    return all(self.valid.values())


class TestLocationdValidityBuffer(unittest.TestCase):
  def test_startup_starts_at_limit_and_recovers_on_first_valid(self):
    msg_invalid = MSG_INVALID_LIMIT
    for _ in range(5):
      msg_invalid = update_msg_invalid(msg_invalid, False)
      self.assertEqual(msg_invalid, MSG_INVALID_LIMIT)
      self.assertFalse(msg_invalid < MSG_INVALID_LIMIT)

    msg_invalid = update_msg_invalid(msg_invalid, True)
    self.assertEqual(msg_invalid, MSG_INVALID_LIMIT - MSG_INVALID_RECOVERY)
    self.assertTrue(msg_invalid < MSG_INVALID_LIMIT)

    # Full recovery to 0.0 after MSG_INVALID_LIMIT / MSG_INVALID_RECOVERY total good cycles
    for _ in range(int(MSG_INVALID_LIMIT / MSG_INVALID_RECOVERY) - 1):
      msg_invalid = update_msg_invalid(msg_invalid, True)
    self.assertEqual(msg_invalid, 0.0)
    self.assertEqual(update_msg_invalid(msg_invalid, True), 0.0)

  def test_single_and_double_blips_absorbed_in_steady_state(self):
    # Single 50 ms invalid cycle
    msg_invalid = 0.0
    msg_invalid = update_msg_invalid(msg_invalid, False)
    self.assertEqual(msg_invalid, 1.0)
    self.assertTrue(msg_invalid < MSG_INVALID_LIMIT)
    msg_invalid = update_msg_invalid(msg_invalid, True)
    self.assertEqual(msg_invalid, 0.5)
    msg_invalid = update_msg_invalid(msg_invalid, True)
    self.assertEqual(msg_invalid, 0.0)

    # Two consecutive invalid cycles still absorbed
    msg_invalid = update_msg_invalid(msg_invalid, False)
    msg_invalid = update_msg_invalid(msg_invalid, False)
    self.assertEqual(msg_invalid, 2.0)
    self.assertTrue(msg_invalid < MSG_INVALID_LIMIT)
    msg_invalid = update_msg_invalid(msg_invalid, True)
    self.assertEqual(msg_invalid, 1.5)

  def test_three_consecutive_invalid_cycles_fault_and_cap(self):
    msg_invalid = 0.0
    # Cycles 1 and 2 stay below limit; cycle 3 (100 ms after first invalid) faults
    for expected in (1.0, 2.0):
      msg_invalid = update_msg_invalid(msg_invalid, False)
      self.assertEqual(msg_invalid, expected)
      self.assertTrue(msg_invalid < MSG_INVALID_LIMIT)

    msg_invalid = update_msg_invalid(msg_invalid, False)
    self.assertEqual(msg_invalid, MSG_INVALID_LIMIT)
    self.assertFalse(msg_invalid < MSG_INVALID_LIMIT)

    # Sustained invalid stream stays capped at limit
    for _ in range(50):
      msg_invalid = update_msg_invalid(msg_invalid, False)
      self.assertEqual(msg_invalid, MSG_INVALID_LIMIT)

    # Single good cycle clears inputs_valid, but immediate next invalid re-faults
    msg_invalid = update_msg_invalid(msg_invalid, True)
    self.assertTrue(msg_invalid < MSG_INVALID_LIMIT)
    msg_invalid = update_msg_invalid(msg_invalid, False)
    self.assertFalse(msg_invalid < MSG_INVALID_LIMIT)

  def test_alternating_invalid_valid_stream_trips_within_400ms(self):
    msg_invalid = 0.0
    trip_cycle = None
    for cycle in range(1, 20):
      all_valid = (cycle % 2) == 0
      msg_invalid = update_msg_invalid(msg_invalid, all_valid)
      if not (msg_invalid < MSG_INVALID_LIMIT):
        trip_cycle = cycle
        break
    # Cycle 1 (0 ms) -> 1.0, cycle 2 -> 0.5, ..., cycle 9 (400 ms after cycle 1) -> 3.0
    self.assertEqual(trip_cycle, 9)

  def test_main_startup_blip_sustained_fault_and_kf_skip(self):
    # 2 startup invalid cycles, 7 steady-state valid cycles, 1 single camOdo blip,
    # 2 valid cycles, 3 consecutive invalid camOdo cycles, 1 recovery cycle.
    ticks = (
      [(False, False)] * 2
      + [(True, True)] * 7
      + [(True, False)]
      + [(True, True)] * 2
      + [(True, False)] * 3
      + [(True, True)]
    )
    fake_sm = _FakeSubMaster(ticks)
    published_inputs_ok: list[bool] = []
    handled_cam_odo_ticks: list[int] = []

    estimator = MagicMock()
    def _handle_log(t, which, msg):
      if which == 'cameraOdometry':
        handled_cam_odo_ticks.append(fake_sm._idx)
      return HandleLogResult.SUCCESS

    def _get_msg(sensors_valid, inputs_valid, filter_initialized):
      published_inputs_ok.append(inputs_valid)
      return object()

    estimator.handle_log.side_effect = _handle_log
    estimator.get_msg.side_effect = _get_msg

    params = MagicMock()
    params.get.return_value = None

    with (
      patch.object(locationd, 'config_realtime_process'),
      patch.object(locationd, 'Params', return_value=params),
      patch.object(locationd, 'LocationEstimator', return_value=estimator),
      patch.object(locationd, 'sensor_all_checks', return_value=True),
      patch.object(locationd.messaging, 'PubMaster', return_value=MagicMock()),
      patch.object(locationd.messaging, 'SubMaster', return_value=fake_sm),
      patch.object(locationd.messaging, 'sub_sock', return_value=MagicMock()),
      patch.object(locationd.messaging, 'drain_sock', return_value=[]),
    ):
      with self.assertRaises(_StopLoop):
        locationd.main()

    expected_inputs_ok = (
      [False, False]         # startup: matches master from cycle 1
      + [True] * 7           # steady-state valid
      + [True]               # single 50 ms cameraOdometry.valid=False blip absorbed
      + [True, True]         # healthy recovery
      + [True, True, False]  # 3 consecutive invalid cycles fault on 3rd
      + [True]               # single good cycle recovers
    )
    self.assertEqual(published_inputs_ok, expected_inputs_ok)

    # Invalid cameraOdometry messages (indices 9, 12, 13, 14) must NEVER reach estimator.handle_log
    for bad_idx in (9, 12, 13, 14):
      self.assertNotIn(bad_idx, handled_cam_odo_ticks)
    # Valid post-init cameraOdometry ticks (e.g. indices 3..8, 10, 11, 15) DO reach estimator.handle_log
    for good_idx in (8, 10, 15):
      self.assertTrue(good_idx in handled_cam_odo_ticks)

  def test_critical_service_inputs_invalid_still_drops_inputs_ok(self):
    # First valid tick initializes filter; next 10 valid ticks return INPUT_INVALID from handle_log.
    ticks = [(True, True)] * 12
    fake_sm = _FakeSubMaster(ticks)
    published_inputs_ok: list[bool] = []

    estimator = MagicMock()
    estimator.handle_log.side_effect = lambda t, which, msg: (
      HandleLogResult.INPUT_INVALID if which == 'cameraOdometry' else HandleLogResult.SUCCESS
    )
    estimator.get_msg.side_effect = lambda sensors_valid, inputs_valid, filter_initialized: (
      published_inputs_ok.append(inputs_valid) or object()
    )

    params = MagicMock()
    params.get.return_value = None

    with (
      patch.object(locationd, 'config_realtime_process'),
      patch.object(locationd, 'Params', return_value=params),
      patch.object(locationd, 'LocationEstimator', return_value=estimator),
      patch.object(locationd, 'sensor_all_checks', return_value=True),
      patch.object(locationd.messaging, 'PubMaster', return_value=MagicMock()),
      patch.object(locationd.messaging, 'SubMaster', return_value=fake_sm),
      patch.object(locationd.messaging, 'sub_sock', return_value=MagicMock()),
      patch.object(locationd.messaging, 'drain_sock', return_value=[]),
    ):
      with self.assertRaises(_StopLoop):
        locationd.main()

    # Tick 0 initializes filter (handle_log not yet called); ticks 1..9 have count 1..9 (< 9.5);
    # ticks 10 and 11 exceed threshold (10, 11 >= 9.5) and must drop inputsOK even with msg_invalid == 0.
    self.assertEqual(published_inputs_ok[:10], [True] * 10)
    self.assertEqual(published_inputs_ok[10:], [False, False])


if __name__ == '__main__':
  unittest.main()
