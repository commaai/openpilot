from collections import deque

from openpilot.selfdrive.controls.controlsd import steering_actuator_limited


def test_steering_actuator_limited_requires_a_matching_recent_request():
  assert not steering_actuator_limited(deque(), 1.0, 0.01)
  assert not steering_actuator_limited(deque([0.99, 1.0, 1.01], maxlen=3), 1.0, 0.01)
  assert steering_actuator_limited(deque([0.5, 0.6, 0.7], maxlen=3), 1.0, 0.01)


def test_steering_actuator_limited_uses_the_threshold():
  requests = deque([0.995], maxlen=3)
  assert not steering_actuator_limited(requests, 1.0, 0.01)
  assert steering_actuator_limited(requests, 1.0, 0.001)
