from math import radians
from unittest.mock import patch

from opendbc.car.structs import car

from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import log, messaging
from openpilot.common.params import Params
from openpilot.common.realtime import DT_DMON
from openpilot.selfdrive.monitoring.policy import AlwaysOnSleepFilter, DriverMonitoring, DRIVER_MONITOR_SETTINGS

EventName = log.OnroadEvent.EventName
dm_settings = DRIVER_MONITOR_SETTINGS()

TEST_TIMESPAN = 120  # seconds
DISTRACTED_SECONDS_TO_ORANGE = dm_settings._VISION_POLICY_ALERT_2_TIMEOUT + 1
DISTRACTED_SECONDS_TO_RED = dm_settings._VISION_POLICY_ALERT_3_TIMEOUT + 1
INVISIBLE_SECONDS_TO_ORANGE = dm_settings._WHEELTOUCH_POLICY_ALERT_2_TIMEOUT + 1
INVISIBLE_SECONDS_TO_RED = dm_settings._WHEELTOUCH_POLICY_ALERT_3_TIMEOUT + 1

def make_msg(face_detected, distracted=False, model_uncertain=False):
  ds = log.DriverStateV2.new_message()
  ds.leftDriverData.faceOrientation = [0., 0., 0.]
  ds.leftDriverData.facePosition = [0., 0.]
  ds.leftDriverData.faceProb = 1. * face_detected
  ds.leftDriverData.leftEyeProb = 1.
  ds.leftDriverData.rightEyeProb = 1.
  ds.leftDriverData.leftBlinkProb = 1. * distracted
  ds.leftDriverData.rightBlinkProb = 1. * distracted
  ds.leftDriverData.faceOrientationStd = [1.*model_uncertain, 1.*model_uncertain, 1.*model_uncertain]
  ds.leftDriverData.facePositionStd = [1.*model_uncertain, 1.*model_uncertain]
  # TODO: test both separately when e2e is used
  ds.leftDriverData.phoneProb = 0.
  ds.leftDriverData.sleepProb = 0.
  return ds


# driver state from neural net, 10Hz
msg_NO_FACE_DETECTED = make_msg(False)
msg_ATTENTIVE = make_msg(True)
msg_DISTRACTED = make_msg(True, distracted=True)
msg_ATTENTIVE_UNCERTAIN = make_msg(True, model_uncertain=True)
msg_DISTRACTED_UNCERTAIN = make_msg(True, distracted=True, model_uncertain=True)
msg_DISTRACTED_BUT_SOMEHOW_UNCERTAIN = make_msg(True, distracted=True, model_uncertain=dm_settings._HI_STD_THRESHOLD*1.5)

# driver interaction with car
car_interaction_DETECTED = True
car_interaction_NOT_DETECTED = False

# some common state vectors
always_no_face = [msg_NO_FACE_DETECTED] * int(TEST_TIMESPAN / DT_DMON)
always_attentive = [msg_ATTENTIVE] * int(TEST_TIMESPAN / DT_DMON)
always_distracted = [msg_DISTRACTED] * int(TEST_TIMESPAN / DT_DMON)
always_true = [True] * int(TEST_TIMESPAN / DT_DMON)
always_false = [False] * int(TEST_TIMESPAN / DT_DMON)

class TestMonitoring(OpenpilotTestCase):
  def _run_seq(self, msgs, interaction, engaged, lowspeed):
    DM = DriverMonitoring()
    alert_lvls = []
    self.sleep_alert_frames = []
    for idx in range(len(msgs)):
      DM._update_states(msgs[idx], [0, 0, 0], 0, engaged[idx], lowspeed[idx])
      # cal_rpy and car_speed don't matter here

      # evaluate events at 10Hz for tests
      DM._update_events(interaction[idx], engaged[idx], lowspeed[idx], 0)
      alert_lvls.append(DM.alert_level)
      if DM.always_on_sleep_filter.warning:
        self.sleep_alert_frames.append(idx)
    assert len(alert_lvls) == len(msgs), f"got {len(alert_lvls)} for {len(msgs)} driverState input msgs"
    return alert_lvls, DM


  # engaged, driver is attentive all the time
  def test_fully_aware_driver(self):
    alert_lvls, d_status = self._run_seq(always_attentive, always_false, always_true, always_false)
    assert all(a == 0 for a in alert_lvls)
    assert d_status.active_policy == log.DriverMonitoringState.MonitoringPolicy.vision

  # engaged, driver is distracted and does nothing
  def test_fully_distracted_driver(self):
    alert_lvls, d_status = self._run_seq(always_distracted, always_false, always_true, always_false)
    s = d_status.settings
    assert alert_lvls[int(s._VISION_POLICY_ALERT_1_TIMEOUT / 2 / DT_DMON)] == 0
    assert alert_lvls[int((s._VISION_POLICY_ALERT_1_TIMEOUT + \
                    (s._VISION_POLICY_ALERT_2_TIMEOUT - s._VISION_POLICY_ALERT_1_TIMEOUT) / 2) / DT_DMON)] == 1
    assert alert_lvls[int((s._VISION_POLICY_ALERT_2_TIMEOUT + \
                    (s._VISION_POLICY_ALERT_3_TIMEOUT - s._VISION_POLICY_ALERT_2_TIMEOUT) / 2) / DT_DMON)] == 2
    assert alert_lvls[int((s._VISION_POLICY_ALERT_3_TIMEOUT + \
                    (TEST_TIMESPAN - 10 - s._VISION_POLICY_ALERT_3_TIMEOUT) / 2) / DT_DMON)] == 3
    assert isinstance(d_status.awareness, float)

  # engaged, distracted past red and beyond the no-response window -> unavailability response + lockout
  def test_distracted_lockout(self):
    alert_lvls, d_status = self._run_seq(always_distracted, always_false, always_true, always_false)
    assert alert_lvls[int(DISTRACTED_SECONDS_TO_RED / DT_DMON)] == 3
    assert d_status.lockout_active
    assert d_status.lockout_time_elapsed == 0
    assert d_status.lockout_count == 1
    assert d_status.alert_3_cnt == 1
    assert d_status.no_response_cnt == d_status.settings._MAX_NO_RESPONSE
    d_status._update_events(False, False, False, False)
    assert d_status.lockout_time_elapsed == 1
    d_status.lockout_time_elapsed = d_status.lockout_duration
    d_status._update_events(False, False, False, False)
    assert not d_status.lockout_active

  # continuous engagement past lockout_duration must not reset noResponseForceDecel or lockout
  def test_no_response_force_decel_holds_past_lockout_duration(self):
    for policy, msgs in (('vision', always_distracted), ('wheeltouch', always_no_face)):
      with self.subTest(policy=policy):
        Params().remove("DriverLockoutCount")
        dm = DriverMonitoring()
        seen_force_decel = False
        first_lockout_frame = None
        for idx, msg in enumerate(msgs):
          dm._update_states(msg, [0, 0, 0], 0, True, False)
          dm._update_events(False, True, False, False)
          state = dm.get_state_packet().driverMonitoringState
          if seen_force_decel:
            assert state.noResponseForceDecel, f"{policy}: noResponseForceDecel dropped on frame {idx} (lockout={state.lockout})"
          if first_lockout_frame is not None:
            assert state.lockout, f"{policy}: lockout dropped on frame {idx}"
          seen_force_decel |= state.noResponseForceDecel
          if first_lockout_frame is None and state.lockout:
            first_lockout_frame = idx
        assert seen_force_decel and first_lockout_frame is not None
        assert len(msgs) > first_lockout_frame + dm.lockout_duration
        assert dm.lockout_count == 1
        assert dm.lockout_time_elapsed == 0

  def test_run_step_red_alert_holds_lockout_and_force_decel(self):
    sm = messaging.SubMaster(['driverStateV2', 'carState', 'selfdriveState', 'modelV2', 'extrinsicsCalibration'])
    dm = DriverMonitoring()

    model_msg = messaging.new_message('modelV2', valid=True)
    model_msg.modelV2.meta.disengagePredictions.brakeDisengageProbs = [0.0]
    model_reader = model_msg.as_reader()
    calib_msg = messaging.new_message('extrinsicsCalibration', valid=True)
    calib_msg.extrinsicsCalibration.rpyCalib = [0.0, 0.0, 0.0]
    calib_reader = calib_msg.as_reader()

    cs_msg = messaging.new_message('carState', valid=True)
    cs_msg.carState.vEgo = 20.0
    cs_msg.carState.gearShifter = car.CarState.GearShifter.drive
    cs_reader = cs_msg.as_reader()

    ss_engaged = messaging.new_message('selfdriveState', valid=True)
    ss_engaged.selfdriveState.enabled = True
    ss_engaged_reader = ss_engaged.as_reader()

    ss_disengaged = messaging.new_message('selfdriveState', valid=True)
    ss_disengaged.selfdriveState.enabled = False
    ss_disengaged_reader = ss_disengaged.as_reader()

    ds_msg = messaging.new_message('driverStateV2', valid=True)
    ds_msg.driverStateV2 = msg_DISTRACTED
    ds_reader = ds_msg.as_reader()

    seen_force_decel = False
    first_lockout_frame = None
    total_engaged = len(always_distracted)
    for idx in range(total_engaged):
      sm.update_msgs(idx * DT_DMON, [ds_reader, cs_reader, ss_engaged_reader, model_reader, calib_reader])
      dm.run_step(sm)
      state = dm.get_state_packet().driverMonitoringState
      if seen_force_decel:
        assert state.noResponseForceDecel
      if first_lockout_frame is not None:
        assert state.lockout
      seen_force_decel |= state.noResponseForceDecel
      if first_lockout_frame is None and state.lockout:
        first_lockout_frame = idx

    assert seen_force_decel and first_lockout_frame is not None
    assert total_engaged > first_lockout_frame + dm.lockout_duration

    for step in range(dm.lockout_duration):
      sm.update_msgs((total_engaged + step) * DT_DMON, [ds_reader, cs_reader, ss_disengaged_reader, model_reader, calib_reader])
      dm.run_step(sm)
      state = dm.get_state_packet().driverMonitoringState
      assert not state.noResponseForceDecel
      assert state.lockout

    sm.update_msgs((total_engaged + dm.lockout_duration) * DT_DMON, [ds_reader, cs_reader, ss_disengaged_reader, model_reader, calib_reader])
    dm.run_step(sm)
    state = dm.get_state_packet().driverMonitoringState
    assert not state.noResponseForceDecel
    assert not state.lockout

  # no face -> wheeltouch red, sustained past the no-response timeout -> unavailability response + lockout
  def test_invisible_lockout(self):
    _, d_status = self._run_seq(always_no_face, always_false, always_true, always_false)
    assert d_status.active_policy == log.DriverMonitoringState.MonitoringPolicy.wheeltouch
    assert d_status.lockout_active
    assert d_status.lockout_count >= 1

  # engaged, no face detected the whole time, no action
  def test_fully_invisible_driver(self):
    alert_lvls, d_status = self._run_seq(always_no_face, always_false, always_true, always_false)
    s = d_status.settings
    assert alert_lvls[int(s._WHEELTOUCH_POLICY_ALERT_1_TIMEOUT / 2 / DT_DMON)] == 0
    assert alert_lvls[int((s._WHEELTOUCH_POLICY_ALERT_1_TIMEOUT + \
                    (s._WHEELTOUCH_POLICY_ALERT_2_TIMEOUT - s._WHEELTOUCH_POLICY_ALERT_1_TIMEOUT) / 2) / DT_DMON)] == 1
    assert alert_lvls[int((s._WHEELTOUCH_POLICY_ALERT_2_TIMEOUT + \
                    (s._WHEELTOUCH_POLICY_ALERT_3_TIMEOUT - s._WHEELTOUCH_POLICY_ALERT_2_TIMEOUT) / 2) / DT_DMON)] == 2
    assert alert_lvls[int((s._WHEELTOUCH_POLICY_ALERT_3_TIMEOUT + \
                    (TEST_TIMESPAN - 10 - s._WHEELTOUCH_POLICY_ALERT_3_TIMEOUT) / 2) / DT_DMON)] == 3
    assert d_status.active_policy == log.DriverMonitoringState.MonitoringPolicy.wheeltouch

  # engaged, down to orange, driver pays attention, back to normal; then down to orange, driver touches wheel
  #  - should have short orange recovery time and no green afterwards; wheel touch only recovers when paying attention
  def test_normal_driver(self):
    ds_vector = [msg_DISTRACTED] * int(DISTRACTED_SECONDS_TO_ORANGE/DT_DMON) + \
                [msg_ATTENTIVE] * int(DISTRACTED_SECONDS_TO_ORANGE/DT_DMON) + \
                [msg_DISTRACTED] * int((DISTRACTED_SECONDS_TO_ORANGE+2)/DT_DMON) + \
                [msg_ATTENTIVE] * (int(TEST_TIMESPAN/DT_DMON)-int((DISTRACTED_SECONDS_TO_ORANGE*3+2)/DT_DMON))
    interaction_vector = [car_interaction_NOT_DETECTED] * int(DISTRACTED_SECONDS_TO_ORANGE*3/DT_DMON) + \
                         [car_interaction_DETECTED] * (int(TEST_TIMESPAN/DT_DMON)-int(DISTRACTED_SECONDS_TO_ORANGE*3/DT_DMON))
    alert_lvls, _ = self._run_seq(ds_vector, interaction_vector, always_true, always_false)
    assert alert_lvls[int(DISTRACTED_SECONDS_TO_ORANGE*0.5/DT_DMON)] == 0
    assert alert_lvls[int((DISTRACTED_SECONDS_TO_ORANGE-0.1)/DT_DMON)] == 2
    assert alert_lvls[int(DISTRACTED_SECONDS_TO_ORANGE*1.5/DT_DMON)] == 0
    assert alert_lvls[int((DISTRACTED_SECONDS_TO_ORANGE*3-0.1)/DT_DMON)] == 2
    assert alert_lvls[int((DISTRACTED_SECONDS_TO_ORANGE*3+0.1)/DT_DMON)] == 2
    assert alert_lvls[int((DISTRACTED_SECONDS_TO_ORANGE*3+2.5)/DT_DMON)] == 0

  # engaged, down to orange, driver dodges camera, then comes back still distracted, down to red, \
  #                          driver dodges, and then touches wheel to no avail, disengages and reengages
  #  - orange/red alert should remain after disappearance, and only disengaging clears red
  def test_biggest_comma_fan(self):
    _invisible_time = 2  # seconds
    ds_vector = always_distracted[:]
    interaction_vector = always_false[:]
    op_vector = always_true[:]
    ds_vector[int(DISTRACTED_SECONDS_TO_ORANGE/DT_DMON):int((DISTRACTED_SECONDS_TO_ORANGE+_invisible_time)/DT_DMON)] \
                                                        = [msg_NO_FACE_DETECTED] * int(_invisible_time/DT_DMON)
    ds_vector[int((DISTRACTED_SECONDS_TO_RED+_invisible_time)/DT_DMON):int((DISTRACTED_SECONDS_TO_RED+2*_invisible_time)/DT_DMON)] \
                                                        = [msg_NO_FACE_DETECTED] * int(_invisible_time/DT_DMON)
    interaction_vector[int((DISTRACTED_SECONDS_TO_RED+2*_invisible_time+0.5)/DT_DMON):int((DISTRACTED_SECONDS_TO_RED+2*_invisible_time+1.5)/DT_DMON)] \
                                                        = [True] * int(1/DT_DMON)
    op_vector[int((DISTRACTED_SECONDS_TO_RED+2*_invisible_time+2.5)/DT_DMON):int((DISTRACTED_SECONDS_TO_RED+2*_invisible_time+3)/DT_DMON)] \
                                                        = [False] * int(0.5/DT_DMON)
    alert_lvls, _ = self._run_seq(ds_vector, interaction_vector, op_vector, always_false)
    assert alert_lvls[int((DISTRACTED_SECONDS_TO_ORANGE+0.5*_invisible_time)/DT_DMON)] == 2
    assert alert_lvls[int((DISTRACTED_SECONDS_TO_RED+1.5*_invisible_time)/DT_DMON)] == 3
    assert alert_lvls[int((DISTRACTED_SECONDS_TO_RED+2*_invisible_time+1.5)/DT_DMON)] == 3
    assert alert_lvls[int((DISTRACTED_SECONDS_TO_RED+2*_invisible_time+3.5)/DT_DMON)] == 0

  # engaged, invisible driver, down to orange, driver touches wheel; then down to orange again, driver appears
  #  - both actions should clear the alert, but momentary appearance should not
  def test_sometimes_transparent_commuter(self):
    for _visible_time in (0.5, 10):
      ds_vector = always_no_face[:]*2
      interaction_vector = always_false[:]*2
      ds_vector[int((2*INVISIBLE_SECONDS_TO_ORANGE+1)/DT_DMON):int((2*INVISIBLE_SECONDS_TO_ORANGE+1+_visible_time)/DT_DMON)] = \
                                                                                               [msg_ATTENTIVE] * int(_visible_time/DT_DMON)
      interaction_vector[int((INVISIBLE_SECONDS_TO_ORANGE)/DT_DMON):int((INVISIBLE_SECONDS_TO_ORANGE+1)/DT_DMON)] = [True] * int(1/DT_DMON)
      alert_lvls, _ = self._run_seq(ds_vector, interaction_vector, 2*always_true, 2*always_false)
      assert alert_lvls[int(dm_settings._WHEELTOUCH_POLICY_ALERT_1_TIMEOUT/2/DT_DMON)] == 0
      assert alert_lvls[int((INVISIBLE_SECONDS_TO_ORANGE-0.1)/DT_DMON)] == 2
      assert alert_lvls[int((INVISIBLE_SECONDS_TO_ORANGE+0.1)/DT_DMON)] == 0
      if _visible_time == 0.5:
        assert alert_lvls[int((INVISIBLE_SECONDS_TO_ORANGE*2+1-0.1)/DT_DMON)] == 2
        assert alert_lvls[int((INVISIBLE_SECONDS_TO_ORANGE*2+1+0.1+_visible_time)/DT_DMON)] == 2
      elif _visible_time == 10:
        assert alert_lvls[int((INVISIBLE_SECONDS_TO_ORANGE*2+1-0.1)/DT_DMON)] == 2
        assert alert_lvls[int((INVISIBLE_SECONDS_TO_ORANGE*2+1+0.1+_visible_time)/DT_DMON)] == 0

  # engaged, invisible driver, down to red, driver appears and then touches wheel, then disengages/reengages
  #  - only disengage will clear the alert
  def test_last_second_responder(self):
    _visible_time = 2  # seconds
    ds_vector = always_no_face[:]
    interaction_vector = always_false[:]
    op_vector = always_true[:]
    ds_vector[int(INVISIBLE_SECONDS_TO_RED/DT_DMON):int((INVISIBLE_SECONDS_TO_RED+_visible_time)/DT_DMON)] = [msg_ATTENTIVE] * int(_visible_time/DT_DMON)
    interaction_vector[int((INVISIBLE_SECONDS_TO_RED+_visible_time)/DT_DMON):int((INVISIBLE_SECONDS_TO_RED+_visible_time+1)/DT_DMON)] = [True] * int(1/DT_DMON)
    op_vector[int((INVISIBLE_SECONDS_TO_RED+_visible_time+1)/DT_DMON):int((INVISIBLE_SECONDS_TO_RED+_visible_time+0.5)/DT_DMON)] = [False] * int(0.5/DT_DMON)
    alert_lvls, _ = self._run_seq(ds_vector, interaction_vector, op_vector, always_false)
    assert alert_lvls[int(dm_settings._WHEELTOUCH_POLICY_ALERT_1_TIMEOUT/2/DT_DMON)] == 0
    assert alert_lvls[int((INVISIBLE_SECONDS_TO_ORANGE-0.1)/DT_DMON)] == 2
    assert alert_lvls[int((INVISIBLE_SECONDS_TO_RED-0.1)/DT_DMON)] == 3
    assert alert_lvls[int((INVISIBLE_SECONDS_TO_RED+0.5*_visible_time)/DT_DMON)] == 3
    assert alert_lvls[int((INVISIBLE_SECONDS_TO_RED+_visible_time+0.5)/DT_DMON)] == 3
    assert alert_lvls[int((INVISIBLE_SECONDS_TO_RED+_visible_time+1+0.1)/DT_DMON)] == 0

  # disengaged, always distracted driver
  #  - dm should stay quiet when not engaged
  def test_pure_dashcam_user(self):
    alert_lvls, _ = self._run_seq(always_distracted, always_false, always_false, always_false)
    assert all(a == 0 for a in alert_lvls)

  # engaged, car stops at traffic light, down to orange, no action, then car starts moving
  #  - should only reach green when stopped, but continues counting down on launch
  def test_long_traffic_light_victim(self):
    _redlight_time = 60  # seconds
    lowspeed_vector = always_true[:]
    lowspeed_vector[int(_redlight_time/DT_DMON):] = [False] * int((TEST_TIMESPAN-_redlight_time)/DT_DMON)
    alert_lvls, d_status = self._run_seq(always_distracted, always_false, always_true, lowspeed_vector)
    s = d_status.settings
    assert alert_lvls[int((_redlight_time-0.1)/DT_DMON)] == 0
    _alert_1_to_2 = s._VISION_POLICY_ALERT_2_TIMEOUT - s._VISION_POLICY_ALERT_1_TIMEOUT
    assert alert_lvls[int((_redlight_time+0.5)/DT_DMON)] == 1
    assert alert_lvls[int((_redlight_time+_alert_1_to_2+0.5)/DT_DMON)] == 2

  # engaged, distracted while moving, then car stops after reaching orange
  #  - should reset timer to pre green at low speed
  def test_distracted_then_stops(self):
    _stop_time = DISTRACTED_SECONDS_TO_ORANGE + 1  # stop 1 second after reaching orange
    lowspeed_vector = always_false[:]
    lowspeed_vector[int(_stop_time/DT_DMON):] = [True] * int((TEST_TIMESPAN-_stop_time)/DT_DMON)
    alert_lvls, _ = self._run_seq(always_distracted, always_false, always_true, lowspeed_vector)
    # just before and briefly after stopping: orange alert; goes away quickly after stopped
    assert alert_lvls[int((_stop_time+0.1)/DT_DMON)] == 2
    assert alert_lvls[int((_stop_time+0.5)/DT_DMON)] == 0

  # engaged, model is somehow uncertain and driver is distracted
  #  - should fall back to wheel touch after uncertain alert
  def test_somehow_indecisive_model(self):
    ds_vector = [msg_DISTRACTED_BUT_SOMEHOW_UNCERTAIN] * int(TEST_TIMESPAN/DT_DMON)
    interaction_vector = always_false[:]
    alert_lvls, d_status = self._run_seq(ds_vector, interaction_vector, always_true, always_false)
    s = d_status.settings
    assert alert_lvls[int((INVISIBLE_SECONDS_TO_ORANGE-1+DT_DMON*s._HI_STD_FALLBACK_TIME-0.1)/DT_DMON)] == 1
    assert alert_lvls[int((INVISIBLE_SECONDS_TO_ORANGE-1+DT_DMON*s._HI_STD_FALLBACK_TIME+0.1)/DT_DMON)] == 2
    assert alert_lvls[int((INVISIBLE_SECONDS_TO_RED-1+DT_DMON*s._HI_STD_FALLBACK_TIME+0.1)/DT_DMON)] == 3


  def test_sleep_alert_timing(self):
    sleep = make_msg(True)
    sleep.leftDriverData.sleepProb = .9
    for frames, cooldown in ((200, 0), (201, 1200), (1000, 401), (1400, 1), (1401, 1200), (2000, 601)):
      levels, dm = self._run_seq([sleep] * frames, always_false, always_false, always_false)
      assert levels == [0] * frames
      assert self.sleep_alert_frames == [frame for frame in (200, 1400) if frame < frames]
      assert dm.always_on_sleep_filter.frames == frames
      msg = dm.get_state_packet().driverMonitoringState
      assert msg.visionPolicyState.alwaysOnSleep.warning == (frames in (201, 1401))
      assert msg.visionPolicyState.alwaysOnSleep.validCount == frames
      assert msg.visionPolicyState.alwaysOnSleep.cooldownCount == cooldown
      assert not msg.alwaysOnLockout and not msg.lockout and not msg.noResponseForceDecel
      assert msg.alert3Count == msg.noResponseCount == 0

    for resumed in (0, 201):
      frames = 200 + 300 + resumed
      levels, dm = self._run_seq([sleep] * frames, always_false, always_false, [False] * 200 + [True] * 300 + [False] * resumed)
      assert self.sleep_alert_frames == ([700] if resumed else [])
      assert levels == [0] * frames and dm.always_on_sleep_filter.frames == resumed

    for engaged in (False, True):
      _, dm = self._run_seq([sleep] * 401, always_false, [engaged] * 200 + [not engaged] * 201, always_false)
      assert self.sleep_alert_frames == [400]
      assert dm.always_on_sleep_filter.frames == 201

  def test_sleep_l1_lockout_until_restart(self):
    sleep = make_msg(True)
    sleep.leftDriverData.sleepProb = .9
    dm = DriverMonitoring()
    for count in range(1, 16):
      for msg in [sleep] * 120 + [msg_ATTENTIVE] * 400:
        dm._update_states(msg, [0, 0, 0], 30, True, False)
        dm._update_events(False, True, False, False)
        if dm.alert_level == 1:
          assert dm.sleep_alert_1_cnt == count
          assert dm.lockout_active == (count == 15)
      assert dm.sleep_alert_1_cnt == count
      assert dm.get_state_packet().driverMonitoringState.sleepAlert1Count == count
      assert dm.lockout_active == (count == 15)

    dm.lockout_time_elapsed = dm.lockout_duration + 1
    for engaged in (False, True):
      dm._update_states(msg_ATTENTIVE, [0, 0, 0], 0, engaged, True)
      dm._update_events(True, engaged, True, False)
      packet = dm.get_state_packet().driverMonitoringState
      assert packet.lockout and packet.lockoutUntilRestart
      assert packet.lockoutMinutesRemaining == 0
      assert dm.sleep_alert_1_cnt == 15

    restarted = DriverMonitoring()
    assert restarted.sleep_alert_1_cnt == 0
    assert restarted.get_state_packet().driverMonitoringState.sleepAlert1Count == 0
    assert not restarted.get_state_packet().driverMonitoringState.lockoutUntilRestart
    assert not restarted.lockout_active

  def test_sleep_l1_entries_only(self):
    sleep = make_msg(True)
    sleep.leftDriverData.sleepProb = .9
    phone = make_msg(True)
    phone.leftDriverData.phoneProb = .9
    no_face_sleep = make_msg(False)
    no_face_sleep.leftDriverData.sleepProb = .9
    for msg, engaged, expected in ((sleep, True, 1), (sleep, False, 0), (msg_DISTRACTED, True, 0),
                                   (phone, True, 0), (no_face_sleep, True, 0)):
      _, dm = self._run_seq([msg] * 240, always_false, [engaged] * 240, always_false)
      assert dm.sleep_alert_1_cnt == expected
      assert not dm.lockout_active

    # Sleep starting during an existing L1 is not a new entry.
    _, dm = self._run_seq([msg_DISTRACTED] * 120 + [sleep] * 40, always_false, always_true, always_false)
    assert dm.sleep_alert_1_cnt == 0

  def test_sleep_resets_require_a_new_episode(self):
    sleep = make_msg(True)
    sleep.leftDriverData.sleepProb = .9
    for field, value in (('sleepProb', .5), ('phoneProb', .2), ('faceOrientation', [radians(20), 0., 0.]),
                         ('faceProb', 0.), ('faceOrientationStd', [1., 1., 1.]), ('faceOrientation', [])):
      with self.subTest(field=field):
        reset = make_msg(True)
        reset.leftDriverData.sleepProb = .9
        setattr(reset.leftDriverData, field, value)
        levels, _ = self._run_seq([sleep] * 1400 + [reset] + [sleep] * 401, always_false, always_false, always_false)
        assert self.sleep_alert_frames == [200, 1601]
        assert levels == [0] * 1802

  def test_sleep_cooldown_without_lockout(self):
    sleep = make_msg(True)
    sleep.leftDriverData.sleepProb = .9
    for idle in (msg_ATTENTIVE, log.DriverStateV2.new_message()):
      for gap in (1, 998, 999):
        msgs = [sleep] * 201 + [idle] * gap + [sleep] * 1200
        levels, dm = self._run_seq(msgs, always_false, always_false, always_false)
        assert self.sleep_alert_frames == [200, 1400]
    msgs = ([sleep] * 201 + [msg_ATTENTIVE]) * 2 + [msg_ATTENTIVE] * 1200
    self._run_seq(msgs, always_false, always_false, always_false)
    assert self.sleep_alert_frames == [200]
    msgs = ([sleep] * 201 + [msg_ATTENTIVE] * 999) * 5
    inactive = [False] * len(msgs)
    levels, dm = self._run_seq(msgs, inactive, inactive, inactive)
    assert self.sleep_alert_frames == [200, 1400, 2600]
    assert dm.always_on_sleep_filter.warning_count == 3
    assert levels == [0] * len(msgs)
    msg = dm.get_state_packet().driverMonitoringState
    assert not msg.lockout and not msg.alwaysOnLockout and not msg.noResponseForceDecel
    assert msg.alert3Count == msg.noResponseCount == msg.lockoutCount == 0
    _, dm = self._run_seq([sleep] * 201, inactive, inactive, inactive)
    assert self.sleep_alert_frames == [200] and dm.always_on_sleep_filter.warning_count == 1

  def test_wheeltouch_excludes_sleep_without_resetting_it(self):
    sleep = make_msg(True)
    sleep.leftDriverData.sleepProb = .9
    msgs = [msg_NO_FACE_DETECTED] * 600 + [sleep] * 400
    _, dm = self._run_seq(msgs, always_false, always_true, always_false)
    assert dm.active_policy == log.DriverMonitoringState.MonitoringPolicy.wheeltouch
    assert dm.always_on_sleep_filter.frames == 400 and not self.sleep_alert_frames
    assert not dm.get_state_packet().driverMonitoringState.alwaysOnLockout
    levels, dm = self._run_seq(msgs + [sleep] * 2, always_false, [True] * 1000 + [False] * 2, always_false)
    assert levels[-2:] == [0, 0]
    assert dm.active_policy == log.DriverMonitoringState.MonitoringPolicy.vision
    assert dm.always_on_sleep_filter.frames == 2 and not self.sleep_alert_frames

  def test_sleep_recovery_preserves_normal_dm_red(self):
    sleep = make_msg(True)
    sleep.leftDriverData.sleepProb = .9
    levels, dm = self._run_seq([sleep] * 380 + [msg_ATTENTIVE] * 40, always_false, [True] * 419 + [False], always_false)
    assert levels[380:] == [3] * 39 + [0]
    assert self.sleep_alert_frames == [200]
    assert dm.always_on_sleep_filter.frames == 0 and dm.awareness == 1.
    assert dm.alert_3_cnt == 1
    with patch.object(AlwaysOnSleepFilter, 'update'):
      normal_levels, _ = self._run_seq([sleep] * 380 + [msg_ATTENTIVE] * 40, always_false, [True] * 419 + [False], always_false)
    assert levels == normal_levels
