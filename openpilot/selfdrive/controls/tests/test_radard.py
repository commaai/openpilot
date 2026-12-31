from openpilot.cereal import messaging
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.radard import RadarD


def _make_msgs(
  v_ego: float,
  lead_prob: float,
  lead_x: float = 21.52,
  lead_v: float = 12.0,
  lead_a: float = -4.0,
  track_id: int = 1,
  d_rel: float = 20.0,
  y_rel: float = 0.0,
  v_rel: float = 0.0,
  include_radar: bool = True,
  radar_fault: bool = False,
  can_error: bool = False,
):
  cs = messaging.new_message('carState', valid=True)
  cs.carState.vEgo = v_ego

  mv = messaging.new_message('modelV2', valid=True)
  mv.modelV2.velocity.x = [v_ego]
  mv.modelV2.init('leadsV3', 2)
  lead = mv.modelV2.leadsV3[0]
  lead.prob = lead_prob
  lead.x = [lead_x]
  lead.y = [0.0]
  lead.v = [lead_v]
  lead.a = [lead_a]
  lead.xStd = [1.0]
  lead.yStd = [1.0]
  lead.vStd = [1.0]

  msgs = [cs.as_reader(), mv.as_reader()]
  if include_radar:
    rt = messaging.new_message('radarTracks', valid=not can_error)
    rt.radarTracks.errors.radarFault = radar_fault
    rt.radarTracks.errors.canError = can_error
    rt.radarTracks.init('points', 1)
    pt = rt.radarTracks.points[0]
    pt.trackId = track_id
    pt.dRel = d_rel
    pt.yRel = y_rel
    pt.vRel = v_rel
    msgs.append(rt.as_reader())
  return msgs


class TestRadarD(OpenpilotTestCase):
  def test_ignores_faulted_and_stale_tracks(self):
    sm = messaging.SubMaster(['modelV2', 'carState', 'radarTracks'], poll='modelV2')
    rd = RadarD()

    for tick in (1, 2):
      sm.update_msgs(tick * DT_MDL, _make_msgs(v_ego=20.0, lead_prob=0.99))
      rd.update(sm, sm['radarTracks'])
    assert rd.radar_state is not None
    assert rd.radar_state.leadOne.radar
    assert 1 in rd.tracks

    sm.update_msgs(3 * DT_MDL, _make_msgs(v_ego=20.0, lead_prob=0.99, radar_fault=True))
    rd.update(sm, sm['radarTracks'])
    assert rd.radar_state is not None
    assert rd.radar_state_valid
    assert not rd.radar_state.leadOne.radar
    assert abs(rd.radar_state.leadOne.vLead - 12.0) < 1e-4
    assert len(rd.tracks) == 0
    assert rd.radar_state.radarErrors.radarFault

    sm.update_msgs(4 * DT_MDL, _make_msgs(v_ego=20.0, lead_prob=0.99, track_id=2))
    rd.update(sm, sm['radarTracks'])
    assert 2 in rd.tracks

    sm.update_msgs(2.0, _make_msgs(v_ego=20.0, lead_prob=0.99, include_radar=False))
    rd.update(sm, sm['radarTracks'])
    assert rd.radar_state is not None
    assert len(rd.tracks) == 0
    assert not rd.radar_state.leadOne.radar

  def test_ignores_can_error_in_low_speed_override(self):
    sm = messaging.SubMaster(['modelV2', 'carState', 'radarTracks'], poll='modelV2')
    rd = RadarD()

    sm.update_msgs(DT_MDL, _make_msgs(v_ego=1.0, lead_prob=0.0, d_rel=2.0, y_rel=0.0, v_rel=0.0, can_error=True))
    rd.update(sm, sm['radarTracks'])
    assert rd.radar_state is not None
    assert not rd.radar_state.leadOne.present
    assert len(rd.tracks) == 0
