from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.selfdrived.state import StateMachine, SOFT_DISABLE_TIME
from openpilot.selfdrive.selfdrived.events import Events, ET, EVENTS, NormalPermanentAlert

State = log.SelfdriveState.OpenpilotState
EventName = log.OnroadEvent.EventName

# The event types that maintain the current state
MAINTAIN_STATES = {State.enabled: (None,), State.disabled: (None,), State.softDisabling: (ET.SOFT_DISABLE,),
                   State.preEnabled: (ET.PRE_ENABLE,), State.overriding: (ET.OVERRIDE_LATERAL, ET.OVERRIDE_LONGITUDINAL)}
ALL_STATES = tuple(State.schema.enumerants.values())
# The event types checked in DISABLED section of state machine
ENABLE_EVENT_TYPES = (ET.ENABLE, ET.PRE_ENABLE, ET.OVERRIDE_LATERAL, ET.OVERRIDE_LONGITUDINAL)


def make_event(event_types: list[str | None]):
  EVENTS[0] = {}
  for ev in event_types:
    if ev is not None:
      EVENTS[0][ev] = NormalPermanentAlert("alert")
  return 0


class TestStateMachine(OpenpilotTestCase):
  def setup_method(self):
    self.events = Events()
    self.state_machine = StateMachine()
    self.state_machine.soft_disable_timer = int(SOFT_DISABLE_TIME / DT_CTRL)

  def test_immediate_disable(self):
    for state in ALL_STATES:
      for et in MAINTAIN_STATES[state]:
        self.events.add(make_event([et, ET.IMMEDIATE_DISABLE]))
        self.state_machine.state = state
        self.state_machine.update(self.events)
        assert State.disabled == self.state_machine.state
        self.events.clear()

  def test_user_disable(self):
    for state in ALL_STATES:
      for et in MAINTAIN_STATES[state]:
        self.events.add(make_event([et, ET.USER_DISABLE]))
        self.state_machine.state = state
        self.state_machine.update(self.events)
        assert State.disabled == self.state_machine.state
        self.events.clear()

  def test_soft_disable(self):
    for state in ALL_STATES:
      for et in MAINTAIN_STATES[state]:
        self.events.add(make_event([et, ET.SOFT_DISABLE]))
        self.state_machine.state = state
        self.state_machine.update(self.events)
        assert self.state_machine.state == (State.disabled if state in (State.disabled, State.preEnabled) else State.softDisabling)
        self.events.clear()

  def test_soft_disable_pre_enable(self):
    self.state_machine.state = State.preEnabled
    self.events.add(EventName.preEnableStandstill)
    self.events.add(EventName.doorOpen)
    enabled, active = self.state_machine.update(self.events)
    assert self.state_machine.state == State.disabled
    assert not enabled
    assert not active
    assert ET.SOFT_DISABLE in self.state_machine.current_alert_types

  def test_soft_disable_pre_enable_multi_step(self):
    self.events.add(EventName.buttonEnable)
    self.events.add(EventName.preEnableStandstill)
    enabled, active = self.state_machine.update(self.events)
    assert self.state_machine.state == State.preEnabled
    assert enabled and not active

    self.events.clear()
    self.events.add(EventName.preEnableStandstill)
    self.events.add(EventName.doorOpen)
    enabled, active = self.state_machine.update(self.events)
    assert self.state_machine.state == State.disabled
    assert not enabled and not active
    assert ET.SOFT_DISABLE in self.state_machine.current_alert_types

    self.events.clear()
    self.events.add(EventName.doorOpen)
    enabled, active = self.state_machine.update(self.events)
    assert self.state_machine.state == State.disabled
    assert not enabled and not active

  def test_soft_disable_timer(self):
    self.state_machine.state = State.enabled
    self.events.add(make_event([ET.SOFT_DISABLE]))
    self.state_machine.update(self.events)
    for _ in range(int(SOFT_DISABLE_TIME / DT_CTRL)):
      assert self.state_machine.state == State.softDisabling
      self.state_machine.update(self.events)

    assert self.state_machine.state == State.disabled

  def test_no_entry(self):
    # Make sure noEntry keeps us disabled
    for et in ENABLE_EVENT_TYPES:
      self.events.add(make_event([ET.NO_ENTRY, et]))
      self.state_machine.update(self.events)
      assert self.state_machine.state == State.disabled
      self.events.clear()

  def test_no_entry_pre_enable(self):
    # preEnabled with noEntry event
    self.state_machine.state = State.preEnabled
    self.events.add(make_event([ET.NO_ENTRY, ET.PRE_ENABLE]))
    self.state_machine.update(self.events)
    assert self.state_machine.state == State.preEnabled

  def test_maintain_states(self):
    # Given current state's event type, we should maintain state
    for state in ALL_STATES:
      for et in MAINTAIN_STATES[state]:
        self.state_machine.state = state
        self.events.add(make_event([et]))
        self.state_machine.update(self.events)
        assert self.state_machine.state == state
        self.events.clear()
