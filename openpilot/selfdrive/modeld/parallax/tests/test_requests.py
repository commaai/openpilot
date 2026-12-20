"""modelV2.modelRequests: filled from the head's blinker, reverse and horn outputs, held and cleared with the controls, empty without them."""
import dataclasses

import numpy as np

from openpilot.selfdrive.modeld.parallax.runner import BLINKER_T, ParallaxRunner
from openpilot.selfdrive.modeld.parallax.tests.test_modeld import simulated_messages

BLINKER = np.column_stack((np.linspace(0.9, 0.4, len(BLINKER_T)), np.full(len(BLINKER_T), 0.05))).astype(np.float32)


def test_no_blinker_output():
  # the packaged head has no blinker output: no requests, also once the plan is there
  messages = [model.modelV2 for model, _ in simulated_messages()]
  assert any(len(m.parallaxPlan.x) for m in messages)
  assert all(len(m.modelRequests.t) == 0 for m in messages)


def test_blinker_output(monkeypatch):
  step = ParallaxRunner.step

  def step_with_blinker(self, *args, **kwargs):
    result = step(self, *args, **kwargs)
    return None if result is None else dataclasses.replace(result, blinker=BLINKER)

  monkeypatch.setattr(ParallaxRunner, 'step', step_with_blinker)
  messages = [model.modelV2 for model, _ in simulated_messages()]
  with_plan = [m for m in messages if len(m.parallaxPlan.x)]
  assert len(with_plan) > 0
  for m in messages:
    # requests come with the head's plan: both from the same forecast
    assert (len(m.modelRequests.t) > 0) == (len(m.parallaxPlan.x) > 0)
  for m in with_plan:
    np.testing.assert_allclose(m.modelRequests.t, BLINKER_T)
    np.testing.assert_allclose(m.modelRequests.leftBlinkerProbs, BLINKER[:, 0], rtol=1e-6)
    np.testing.assert_allclose(m.modelRequests.rightBlinkerProbs, BLINKER[:, 1], rtol=1e-6)
    assert len(m.modelRequests.reverseProbs) == 0


REVERSE = np.linspace(0.02, 0.6, len(BLINKER_T)).astype(np.float32)


def test_reverse_output(monkeypatch):
  step = ParallaxRunner.step

  def step_with_reverse(self, *args, **kwargs):
    result = step(self, *args, **kwargs)
    return None if result is None else dataclasses.replace(result, reverse=REVERSE)

  monkeypatch.setattr(ParallaxRunner, 'step', step_with_reverse)
  messages = [model.modelV2 for model, _ in simulated_messages()]
  with_plan = [m for m in messages if len(m.parallaxPlan.x)]
  assert len(with_plan) > 0
  for m in with_plan:
    # a head with a reverse output and no blinker output: reverse only
    np.testing.assert_allclose(m.modelRequests.t, BLINKER_T)
    np.testing.assert_allclose(m.modelRequests.reverseProbs, REVERSE, rtol=1e-6)
    assert len(m.modelRequests.leftBlinkerProbs) == 0


HORN = np.linspace(0.01, 0.3, len(BLINKER_T)).astype(np.float32)


def test_horn_output(monkeypatch):
  step = ParallaxRunner.step

  def step_with_horn(self, *args, **kwargs):
    result = step(self, *args, **kwargs)
    return None if result is None else dataclasses.replace(result, horn=HORN)

  monkeypatch.setattr(ParallaxRunner, 'step', step_with_horn)
  messages = [model.modelV2 for model, _ in simulated_messages()]
  with_plan = [m for m in messages if len(m.parallaxPlan.x)]
  assert len(with_plan) > 0
  for m in messages:
    # the horn comes with the head's plan, from the same forecast
    assert (len(m.modelRequests.hornProbs) > 0) == (len(m.parallaxPlan.x) > 0)
  for m in with_plan:
    # a head with a horn output only: the horn, no blinker or reverse probabilities (no request alerts)
    np.testing.assert_allclose(m.modelRequests.t, BLINKER_T)
    np.testing.assert_allclose(m.modelRequests.hornProbs, HORN, rtol=1e-6)
    assert len(m.modelRequests.leftBlinkerProbs) == 0 and len(m.modelRequests.reverseProbs) == 0
