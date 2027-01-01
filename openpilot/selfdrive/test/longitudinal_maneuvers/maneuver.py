import numpy as np

from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR
from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.controls.radard import KalmanParams, RADAR_TO_CAMERA, Track
from openpilot.selfdrive.modeld.constants import ModelConstants

LEAD_STEPS = (np.asarray(ModelConstants.LEAD_T_IDXS) / DT_MDL).astype(int)


class Maneuver:
  def __init__(self, title, duration, **kwargs):
    # scenario
    self.title = title
    initial_v_ego = kwargs.get("initial_speed", 0.0)
    initial_x_lead = kwargs.get("initial_distance_lead", 200.0)

    breakpoints = kwargs.get("breakpoints", [0.0, duration])
    v_lead_values = kwargs.get("speed_lead_values", [0.0] * len(breakpoints))
    v_cruise_values = kwargs.get("cruise_values", [50.0] * len(breakpoints))

    self.enabled = kwargs.get("enabled", True)
    self.personality = kwargs.get("personality", 0)
    self.force_decel = kwargs.get("force_decel", False)

    # eval
    self.ensure_start = kwargs.get("ensure_start", False)

    # perception
    self.lead_relevancy = kwargs.get("lead_relevancy", False)
    self.only_lead2 = kwargs.get("only_lead2", False)
    self.only_radar = kwargs.get("only_radar", False)
    prob_lead_values = kwargs.get("prob_lead_values", [1.0] * len(breakpoints))
    model_v_lead_values = kwargs.get("model_speed_lead_values", None)
    model_breakpoints = kwargs.get("model_breakpoints", breakpoints)

    # ego state, to be simulated
    n_steps = round(duration / DT_MDL)
    self.t = np.arange(n_steps + 1) * DT_MDL
    self.x_ego = np.zeros_like(self.t)
    self.v_ego = np.zeros_like(self.t)
    self.a_ego = np.zeros_like(self.t)
    self.v_ego[0] = initial_v_ego

    # lead state, known in advance
    # extend so we can populate fake model predicted traj
    lead_t = np.arange(n_steps + LEAD_STEPS[-1] + 1) * DT_MDL
    self.v_lead = np.interp(lead_t, breakpoints, v_lead_values)
    self.a_lead = np.diff(self.v_lead, prepend=self.v_lead[0]) / DT_MDL
    self.x_lead = np.cumsum(np.r_[initial_x_lead, self.v_lead[:-1] * DT_MDL])
    if model_v_lead_values is not None:
      self.model_v_lead = np.interp(lead_t, model_breakpoints, model_v_lead_values)
      self.model_a_lead = np.diff(self.model_v_lead, prepend=self.model_v_lead[0]) / DT_MDL
      self.model_x_lead = np.cumsum(np.r_[initial_x_lead, self.model_v_lead[:-1] * DT_MDL])
    else:
      self.model_v_lead = self.v_lead
      self.model_a_lead = self.a_lead
      self.model_x_lead = self.x_lead
    self.prob_lead = np.zeros_like(self.t) if self.only_radar else np.interp(self.t, breakpoints, prob_lead_values)
    self.lead_present = np.logical_and(self.lead_relevancy, np.logical_or(self.only_radar, self.prob_lead > 0.5))
    self.v_cruise = np.interp(self.t, breakpoints, v_cruise_values)

  def _make_messages(self, i):
    v_ego = float(self.v_ego[i])
    v_lead = float(self.v_lead[i])
    prob = float(self.prob_lead[i]) if self.lead_relevancy else 0.0
    d_rel = max(0., float(self.x_lead[i] - self.x_ego[i])) if self.lead_relevancy else 200.
    v_rel = v_lead - v_ego if self.lead_relevancy else 0.
    self.track.update(d_rel, 0.0, v_rel, v_lead)
    lead = log.RadarState.LeadData(**(self.track.get_RadarState(prob) | {'present': bool(self.lead_present[i])}))
    radar = log.RadarState(leadTwo=lead)
    if not self.only_lead2:
      radar.leadOne = lead

    model = log.ModelDataV2()
    future = i + LEAD_STEPS
    camera_x = self.x_ego[i] - RADAR_TO_CAMERA
    future_x = (self.x_lead[i] + (self.model_x_lead[future] - self.model_x_lead[i]) - camera_x).tolist()
    future_v = self.model_v_lead[future].tolist()
    future_a = self.model_a_lead[future].tolist()
    for j, model_lead in enumerate(model.init('leadsV3', len(ModelConstants.LEAD_T_OFFSETS))):
      model_lead.prob = 0.0 if self.only_lead2 and j != 1 else prob
      model_lead.probTime = ModelConstants.LEAD_T_OFFSETS[j]
      model_lead.t = ModelConstants.LEAD_T_IDXS
      model_lead.x = future_x
      model_lead.v = future_v
      model_lead.a = future_a

    # Model requests more acceleration so the lead policy must handle slowdowns.
    model.action.desiredAcceleration = float(self.a_ego[i] + 0.5)
    return {
      'radarState': radar,
      'modelV2': model,
      'carState': car.CarState(vEgo=v_ego, standstill=v_ego < 0.01, vCruise=float(self.v_cruise[i] * CV.MS_TO_KPH)),
      'controlsState': log.ControlsState(longControlState=LongCtrlState.pid if self.enabled else LongCtrlState.off, forceDecel=self.force_decel),
      'selfdriveState': log.SelfdriveState(personality=self.personality),
      'vehicleParameters': log.VehicleParameters(),
    }

  def _step(self, i):
    self.planner.update(self._make_messages(i))
    a_ego = self.planner.output_a_target
    if self.planner.output_should_stop:
      a_ego = min(-0.5, a_ego)
    v_ego = self.v_ego[i] + a_ego * DT_MDL
    if v_ego <= 0.:
      v_ego = a_ego = 0.
    self.v_ego[i + 1] = v_ego
    self.a_ego[i + 1] = a_ego
    self.x_ego[i + 1] = self.x_ego[i] + v_ego * DT_MDL

  def evaluate(self):
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
    self.planner = LongitudinalPlanner(CP, init_v=self.v_ego[0])
    self.track = Track(0, float(self.v_lead[0]), KalmanParams(DT_MDL))
    for i in range(len(self.t) - 1):
      self._step(i)

    x_lead, v_lead = self.x_lead[:len(self.t)], self.v_lead[:len(self.t)]
    d_rel = x_lead - self.x_ego

    valid = True
    if np.any(d_rel[self.lead_present] < 0.4):
      print('Crashed!!!!')
      valid = False

    if self.ensure_start and self.lead_relevancy:
      not_starting_since = None
      not_starting = (v_lead > self.v_ego) & (self.a_ego < 1e-3)
      for now, waiting in zip(self.t, not_starting, strict=True):
        if not waiting:
          not_starting_since = None
        elif not_starting_since is None:
          not_starting_since = now
        elif now - not_starting_since > 0.5:
          print('LongitudinalPlanner not starting!')
          valid = False
          break

    if self.force_decel and self.v_ego[-1] > 0.1 and self.a_ego[-1] > -0.04:
      print('Not stopping with force decel')
      valid = False

    print('maneuver end', valid)
    logs = np.column_stack((self.t, self.x_ego, x_lead, self.v_ego, v_lead, self.a_ego, d_rel))
    return valid, logs
