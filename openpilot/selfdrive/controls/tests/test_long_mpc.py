import math
from unittest import mock

import numpy as np

from openpilot.cereal import log
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc


def _make_radar_state(d_rel=20.0, v_lead=10.0, a_lead_k=0.0, model_prob=0.0):
  radar_state = log.RadarState.new_message()
  radar_state.leadOne.present = True
  radar_state.leadOne.dRel = d_rel
  radar_state.leadOne.vLead = v_lead
  radar_state.leadOne.aLeadK = a_lead_k
  radar_state.leadOne.aLeadTau = 1.5
  radar_state.leadOne.modelProb = model_prob
  return radar_state


class TestLongitudinalMpc(OpenpilotTestCase):
  def _assert_recovers_after_reset(self, bad_model, bad_radar):
    mpc = LongitudinalMpc()
    with mock.patch.object(mpc, "reset", wraps=mpc.reset) as reset_mock:
      mpc.set_cur_state(20.0, 0.0)
      mpc.update(bad_model, bad_radar)
      self.assertEqual(reset_mock.call_count, 1)

      mpc.set_cur_state(20.0, 0.0)
      mpc.update(None, _make_radar_state())
      self.assertEqual(reset_mock.call_count, 1)

    self.assertEqual(mpc.solution_status, 0)
    self.assertEqual(mpc.v_solution[0], 20.0)
    self.assertLess(mpc.a_solution[1], 0.0)
    self.assertTrue(np.all(np.isfinite(mpc.v_solution)))
    self.assertTrue(np.all(np.isfinite(mpc.a_solution)))

  def test_recovers_after_nan_radar_lead(self):
    for field in ("d_rel", "v_lead", "a_lead_k"):
      with self.subTest(field=field):
        self._assert_recovers_after_reset(None, _make_radar_state(**{field: math.nan}))

  def test_recovers_after_nan_model_lead_accel(self):
    model_v2 = log.ModelDataV2.new_message()
    model_v2.init("leadsV3", 2)
    model_v2.leadsV3[0].a = [math.nan] * 6
    self._assert_recovers_after_reset(model_v2, _make_radar_state(model_prob=0.9))
